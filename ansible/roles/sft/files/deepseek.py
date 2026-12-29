"""DeepSeek V4.1 Flash for training: every released weight stays frozen, and small adapters learn.

This is the text path of DeepSeek's MIT-licensed reference model (inference/model.py and engram.py in the
checkpoint), written for whole sequences and with gradients. Tensor names are the ones in the checkpoint.

The adapters change `wo_a`, the first half of each layer's attention output. It is the one attention
projection that the server keeps in BF16. The others are rounded to FP8 again, which erases small updates.
"""
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import common
import frozen
from common import INDEX, in_parts, linear

NOT_TEXT = ("mtp.", "vision.", "aligner.", "image_")


def read_config(path):
    raw = json.loads((Path(path) / "config.json").read_text())
    c = SimpleNamespace(**raw["text_config"])
    quantization = raw["quantization_config"]
    supported = {
        "model_type": raw["model_type"] == "deepseek_v41",
        "FP8 weights in 32 x 32 blocks": quantization["weight_block_size"] == [32, 32] and quantization["scale_fmt"] == "ue8m0",
        "FP4 experts": quantization["expert_dtype"] == "fp4",
        "scoring_func": c.scoring_func == "sqrtsoftplus" and c.norm_topk_prob,
        "one shared expert": c.n_shared_experts == 1,
        "rope_scaling": c.rope_scaling["rope_type"] == "yarn",
        "kv sources that also index": set(c.kv_source_layer_ids) <= set(c.index_source_layer_ids),
    }
    wrong = [name for name, good in supported.items() if not good]
    if wrong:
        raise ValueError(f"This is not the DeepSeek V4.1 layout the trainer supports: {', '.join(wrong)}")
    return c


def expected_tensors(c):
    """Every text tensor in the checkpoint: name -> (kind, shape). Kinds fp8 and fp4 also have a .scale."""
    d, inner, q, o, heads = c.hidden_size, c.moe_intermediate_size, c.q_lora_rank, c.o_lora_rank, c.num_attention_heads * c.head_dim
    copies = c.hc_mult
    tensors = {"embed.weight": ("float", (c.vocab_size, d)), "norm.weight": ("float", (d,)), "head.weight": ("float", (c.vocab_size, d))}
    for n in range(c.num_hidden_layers):
        layer = {
            "attn.attn_sink": ("float", (c.num_attention_heads,)),
            "attn.wq_a.weight": ("fp8", (q, d)), "attn.q_norm.weight": ("float", (q,)), "attn.wq_b.weight": ("fp8", (heads, q)),
            "attn.wkv.weight": ("fp8", (c.head_dim, d)), "attn.kv_norm.weight": ("float", (c.head_dim,)),
            "attn.wo_a.weight": ("fp8", (c.o_groups * o, heads // c.o_groups)), "attn.wo_b.weight": ("fp8", (d, c.o_groups * o)),
            "attn_norm.weight": ("float", (d,)), "ffn_norm.weight": ("float", (d,)),
            "ffn.gate.weight": ("float", (c.n_routed_experts, d)), "ffn.gate.bias": ("float", (c.n_routed_experts,)),
        }
        for part in ("attn", "ffn"):
            layer[f"hc_{part}_fn"] = ("float", ((2 + copies) * copies, copies * d))
            layer[f"hc_{part}_base"] = ("float", ((2 + copies) * copies,))
            layer[f"hc_{part}_scale"] = ("float", (3,))
        for expert in ("shared_experts", *(f"experts.{e}" for e in range(c.n_routed_experts))):
            kind = "fp8" if expert == "shared_experts" else "fp4"
            for name, shape in (("w1", (inner, d)), ("w2", (d, inner)), ("w3", (inner, d))):
                layer[f"ffn.{expert}.{name}.weight"] = (kind, shape)
        if n in c.kv_source_layer_ids:
            layer["attn.compressor.wkv.weight"] = ("float", (c.head_dim, d))
            layer["attn.compressor.norm.weight"] = ("float", (c.head_dim,))
            if c.compress_ratios[n] > 1:
                layer["attn.compressor.wgate.weight"] = ("float", (c.head_dim, d))
            layer["attn.indexer.wk.weight"] = ("float", (c.index_head_dim, c.head_dim))
            layer["attn.indexer.k_norm.weight"] = ("float", (c.index_head_dim,))
        if n in c.index_source_layer_ids:
            layer["attn.indexer.wq_b.weight"] = ("fp8", (c.index_n_heads * c.index_head_dim, q))
            layer["attn.indexer.weights_proj.weight"] = ("float", (c.index_n_heads, d))
        if n in c.engram_layer_ids:
            rows = c.engram_num_embeddings[c.engram_layer_ids.index(n)]
            columns = (c.engram_max_ngram_size - 1) * c.engram_n_heads
            layer["engram.embed.weight"] = ("table", (rows, c.engram_head_dim))
            layer["engram.wkv.weight"] = ("fp8", ((copies + 1) * d, columns * c.engram_head_dim))
            layer["engram.q_weight"] = layer["engram.k_weight"] = ("float", (copies, d))
        tensors.update({f"layers.{n}.{name}": value for name, value in layer.items()})
    return tensors


class Files(common.Files):
    def __init__(self, path, config):
        super().__init__(path)
        self.expected = expected_tensors(config)
        scale = lambda name: name.removesuffix("weight") + "scale"
        plain = {name for name in self.expected if name.endswith(".wo_a.weight") and scale(name) not in self.where}
        needed = set(self.expected) | {scale(n) for n, (kind, _) in self.expected.items() if kind != "float" and n not in plain}
        self.require(needed, lambda name: name.startswith(NOT_TEXT) or name.endswith(".gate.bias_vl"))

    def pair(self, name):
        """A quantized weight and its scale, checked against the type and shape they must have."""
        kind, shape = self.expected[name]
        weight, scale = self.raw(name), self.raw(name.removesuffix("weight") + "scale")
        stored = (shape[0], shape[1] // 2) if kind == "fp4" else shape
        blocks = (-(-shape[0] // 32), -(-shape[1] // 32)) if kind == "fp8" else (shape[0], shape[1] // 32)
        dtype = torch.int8 if kind == "fp4" else torch.float8_e4m3fn
        if (weight.shape, scale.shape, weight.dtype, scale.dtype) != (stored, blocks, dtype, torch.float8_e8m0fnu):
            raise ValueError(f"{name} is not the expected {kind} tensor")
        return weight, scale

    def dense(self, name, device):
        """A weight in BF16, or in its own type if it is stored unrounded."""
        kind, shape = self.expected[name]
        if kind == "fp8" and name.removesuffix("weight") + "scale" in self.where:
            weight, scale = self.pair(name)
            return frozen.unpack_fp8(weight.to(device), scale.to(device))
        return self.unrounded(name, shape).to(device)

    def layer(self, n, config, device):
        prefix = f"layers.{n}."
        names = [name for name in self.expected if name.startswith(prefix)]
        weights = {name.removeprefix(prefix): self.dense(name, device) for name in names if self.expected[name][0] in ("float", "fp8")}
        for part in ("w1", "w2", "w3"):
            packed = [self.pair(f"{prefix}ffn.experts.{e}.{part}.weight") for e in range(config.n_routed_experts)]
            weights[f"ffn.experts.{part}"] = tuple(torch.stack([p[i] for p in packed]).to(device) for i in (0, 1))
        return weights


class Engram:
    """The n-gram memory. Its tables hold 200 GB, so they stay on the host and only the needed rows move."""

    def __init__(self, files, config, tokenizer):
        self.config = c = config
        self.tables = {n: files.pair(f"layers.{n}.engram.embed.weight") for n in c.engram_layer_ids}
        if not c.engram_layer_ids:
            return
        token_map, size = self.merge_similar_tokens(tokenizer)
        if size != c.engram_compressed_vocab_size:
            raise ValueError(f"The tokenizer gives {size} n-gram tokens, not {c.engram_compressed_vocab_size}")
        self.token_map, self.pad = torch.tensor(token_map), token_map[c.engram_pad_token_id]
        used, self.hashes = set(), {}
        largest = max(1, numpy.iinfo(numpy.int64).max // size // 2)
        for n, rows in zip(c.engram_layer_ids, c.engram_num_embeddings):
            primes = []
            for _ in range(c.engram_max_ngram_size - 1):
                candidate = c.engram_vocab_size - 1
                for _ in range(c.engram_n_heads):
                    candidate += 1
                    while candidate in used or any(candidate % k == 0 for k in range(2, math.isqrt(candidate) + 1)):
                        candidate += 1
                    used.add(candidate)
                    primes.append(candidate)
            if sum(primes) != rows:
                raise ValueError(f"The n-gram table of layer {n} has {rows} rows, not {sum(primes)}")
            random = numpy.random.default_rng(10007 * n).integers(0, largest, c.engram_max_ngram_size, dtype=numpy.int64)
            primes = torch.tensor(primes)
            self.hashes[n] = torch.tensor(random * 2 + 1), primes, primes.cumsum(0) - primes

    @staticmethod
    def merge_similar_tokens(tokenizer):
        """Give tokens that differ only in case, accents or outer spaces one shared id, in vocabulary order."""
        from tokenizers import Regex, normalizers as n
        space = "\ue000"
        simplify = n.Sequence([n.NFKC(), n.NFD(), n.StripAccents(), n.Lowercase(), n.Replace(Regex(r"[ \t\r\n]+"), " "),
                               n.Replace(Regex(r"^ $"), space), n.Strip(), n.Replace(space, " ")])
        backend, ids, token_map = tokenizer.backend_tokenizer, {}, []
        for token in range(len(tokenizer)):
            text = backend.decode([token], skip_special_tokens=False)
            key = backend.id_to_token(token) if "\ufffd" in text else simplify.normalize_str(text) or text
            token_map.append(ids.setdefault(key, len(ids)))
        return token_map, len(ids)

    def rows(self, n, ids):
        """Hash the 2-, 3- and 4-grams that end at each token into table rows."""
        multipliers, primes, offsets = self.hashes[n]
        c, tokens = self.config, self.token_map[ids]
        mixed, columns = tokens * multipliers[0], []
        for back in range(1, c.engram_max_ngram_size):
            earlier = F.pad(tokens, (back, 0), value=self.pad)[:, :tokens.shape[1]]
            mixed = mixed ^ earlier * multipliers[back]
            columns.append(mixed[..., None] % primes[(back - 1) * c.engram_n_heads:back * c.engram_n_heads])
        return torch.cat(columns, -1) + offsets

    def look_up(self, ids):
        found = {}
        for n, (table, scales) in self.tables.items():
            rows = self.rows(n, ids)
            values = table.view(torch.uint8)[rows].view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32))
            scale = scales.view(torch.uint8)[rows].view(torch.float8_e8m0fnu).float()
            found[n] = (values * scale[..., None]).flatten(2).to(common.NARROW)
        return found


def norm(x, weight, eps):
    wide = x.to(common.WIDE)
    return (weight * wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def rotate(x, cos, sin):
    """Turn the last values of x, in neighbouring pairs, by the angle of their position."""
    size = 2 * cos.shape[-1]
    first, second = x[..., -size:].to(common.WIDE).unflatten(-1, (-1, 2)).unbind(-1)
    turned = torch.stack((first * cos - second * sin, first * sin + second * cos), -1).flatten(-2)
    return torch.cat((x[..., :-size], turned.to(x.dtype)), -1)


def rotary_angles(c, compressed, length):
    size = c.qk_rope_head_dim
    base = c.compress_rope_theta if compressed else c.rope_theta
    speed = 1.0 / base ** (torch.arange(0, size, 2, dtype=common.WIDE) / size)
    if compressed:
        yarn = c.rope_scaling
        turns = lambda n: size * math.log(yarn["original_max_position_embeddings"] / (n * 2 * math.pi)) / (2 * math.log(base))
        low, high = max(math.floor(turns(yarn["beta_fast"])), 0), min(math.ceil(turns(yarn["beta_slow"])), size - 1)
        ramp = ((torch.arange(size // 2, dtype=common.WIDE) - low) / max(high - low, 1e-3)).clamp(0, 1)
        speed = speed / yarn["factor"] * ramp + speed * (1 - ramp)
    return torch.outer(torch.arange(length), speed)


def attend(q, places, kv, sink):
    """Each query sees only its own places in kv (-1 is none), plus a learned sink that adds nothing."""
    batch = torch.arange(len(kv), device=kv.device)[:, None, None]
    seen = kv[batch, places.clamp_min(0)].to(common.WIDE)
    score = q.to(common.WIDE) @ seen.mT * q.shape[-1] ** -0.5
    score = score.masked_fill((places < 0).unsqueeze(2), -torch.inf)
    score = torch.cat((score, sink.to(score.dtype)[:, None].expand(*score.shape[:3], 1)), -1)
    return (score.softmax(-1)[..., :-1] @ seen).to(q.dtype)


def swiglu(x, share, weights, limit, multiply):
    gate, up = multiply(x, weights["w1"]).to(common.WIDE), multiply(x, weights["w3"]).to(common.WIDE)
    hidden = F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)
    if share is not None:
        hidden = share[:, None] * hidden
    return multiply(frozen.fp8(hidden.to(x.dtype)), weights["w2"])


def mixing(copies, weights, part, c):
    """How the parallel residual copies combine: into the next input, out of this one, and with each other."""
    k, flat = c.hc_mult, copies.flatten(2).to(common.WIDE)
    fn, base, scale = (weights[f"hc_{part}_{name}"].to(common.WIDE) for name in ("fn", "base", "scale"))
    raw = F.linear(flat, fn) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + c.rms_norm_eps)
    into = torch.sigmoid(raw[..., :k] * scale[0] + base[:k]) + c.hc_eps
    out = 2 * torch.sigmoid(raw[..., k:2 * k] * scale[1] + base[k:2 * k])
    across = (raw[..., 2 * k:] * scale[2] + base[2 * k:]).unflatten(-1, (k, k)).softmax(-1) + c.hc_eps
    across = across / (across.sum(-2, keepdim=True) + c.hc_eps)
    for _ in range(c.hc_sinkhorn_iters - 1):
        across = across / (across.sum(-1, keepdim=True) + c.hc_eps)
        across = across / (across.sum(-2, keepdim=True) + c.hc_eps)
    return into, out, across


def collapse(copies, into):
    return (into[..., None] * copies.to(common.WIDE)).sum(2).to(copies.dtype)


def expand(x, copies, out, across):
    return (out[..., None] * x[..., None, :] + across.mT @ copies.to(common.WIDE)).to(x.dtype)


class DeepSeek:
    """The frozen model spread over the GPUs, with one trainable adapter pair per layer if rank > 0."""

    output = "merged"  # The saved candidate is a whole checkpoint, because the server has no LoRA support for this model.

    @staticmethod
    def check(path, tokenizer, sequences):
        """Test the files without a GPU, and return the bytes a candidate needs. The look-ups also bring the table rows into the page cache."""
        config = read_config(path)
        files = Files(path, config)
        engram = Engram(files, config, tokenizer)
        for ids in sequences:
            engram.look_up(torch.tensor([ids]))
        rewritten = {file for name, file in files.where.items() if name.endswith(".wo_a.weight")}
        return int(1.01 * sum((files.path / file).stat().st_size for file in rewritten))  # BF16 makes them slightly larger.

    @classmethod
    def saved_candidate(cls, path, folder, tokenizer, devices):
        return cls(folder, tokenizer, devices)

    def __init__(self, path, tokenizer, devices, rank=0, seed=0):
        self.path, self.config = Path(path), read_config(path)
        c, self.files = self.config, Files(path, self.config)
        count = c.num_hidden_layers
        self.devices = common.spread(count, devices)
        with ThreadPoolExecutor(8) as pool:
            self.layers = list(pool.map(lambda n: self.files.layer(n, c, self.devices[n]), range(count)))
        self.embed = self.files.dense("embed.weight", self.devices[0])
        self.norm, self.head = (self.files.dense(f"{name}.weight", self.devices[-1]).to(common.WIDE) for name in ("norm", "head"))
        self.engram = Engram(self.files, c, tokenizer)
        width, random = c.num_attention_heads * c.head_dim // c.o_groups, torch.Generator().manual_seed(seed)
        self.adapters = [common.new_adapter(rank, width, c.o_lora_rank, random, device, (c.o_groups,)) for device in self.devices if rank]

    def parameters(self):
        return {f"layers.{n}.attn.wo_a.{name}": t for n, pair in enumerate(self.adapters) for name, t in zip(("a", "b"), pair)}

    def output_weight(self, n, a=None, b=None):
        weight = self.layers[n]["attn.wo_a.weight"].unflatten(0, (self.config.o_groups, -1))
        return weight if a is None else frozen.merge(weight, a, b)

    def attention(self, n, x, adapter, shared, angles):
        c, w, length = self.config, self.layers[n], x.shape[1]
        eps, ratio = c.rms_norm_eps, c.compress_ratios[n]
        cos, sin = angles.cos(), angles.sin()
        rounded = frozen.fp8(x)
        query = frozen.fp8(norm(linear(rounded, w["attn.wq_a.weight"]), w["attn.q_norm.weight"], eps))
        q = linear(query, w["attn.wq_b.weight"]).unflatten(-1, (c.num_attention_heads, c.head_dim))
        q = rotate(q, cos[:, None], sin[:, None])
        kv = frozen.fp8(rotate(norm(linear(rounded, w["attn.wkv.weight"]), w["attn.kv_norm.weight"], eps), cos, sin))
        position = torch.arange(length, device=x.device)
        places = position[:, None] - position[:c.sliding_window]
        places = places.clamp_min(-1).expand(len(x), -1, -1)
        if ratio:
            memory, index_keys, found = shared
            if n in c.kv_source_layer_ids:
                latent = self.compress(w, x, ratio)
                starts = position[:latent.shape[1]] * ratio
                memory = frozen.fp4(rotate(latent, cos[starts], sin[starts]), 16, "e4m3")
                with torch.no_grad():
                    index_keys = norm(linear(latent, w["attn.indexer.wk.weight"]), w["attn.indexer.k_norm.weight"], eps)
                    index_keys = frozen.fp4(rotate(index_keys, cos[starts], sin[starts]), 32, "e8m0")
            if n in c.index_source_layer_ids:
                found = self.search(w, x, query, index_keys, ratio, cos, sin)
            shared = memory, index_keys, found
            places = torch.cat((places, torch.where(found < 0, -1, found + length)), -1)
            kv = torch.cat((kv, memory), 1)
        o = in_parts(lambda q, places: attend(q, places, kv, w["attn.attn_sink"]), q, places)
        o = rotate(o, cos[:, None], -sin[:, None])
        o = frozen.fp8(o.flatten(2).unflatten(-1, (c.o_groups, -1)))
        o = torch.einsum("bsgi,goi->bsgo", o, self.output_weight(n, *adapter).to(o.dtype))
        return linear(frozen.fp8(o.flatten(2)), w["attn.wo_b.weight"]), shared

    def compress(self, w, x, ratio):
        """One key-value per `ratio` tokens, for the long-range memory that several layers share."""
        if ratio == 1:
            pooled = linear(x, w["attn.compressor.wkv.weight"])
        else:
            wide = x[:, :x.shape[1] // ratio * ratio].to(common.WIDE)
            value, score = (linear(wide, w[f"attn.compressor.{name}.weight"]).unflatten(1, (-1, ratio)) for name in ("wkv", "wgate"))
            pooled = (value * score.softmax(2)).sum(2).to(x.dtype)
        return norm(pooled, w["attn.compressor.norm.weight"], self.config.rms_norm_eps)

    @torch.no_grad()
    def search(self, w, x, query, keys, ratio, cos, sin):
        """Choose the memory entries each token may read. A choice has no gradient."""
        c, count = self.config, keys.shape[1]
        if count > c.candidate_topk_blocks * c.candidate_block_size:
            raise ValueError("Sequences this long need the two-level search, which this trainer leaves out")
        q = linear(query, w["attn.indexer.wq_b.weight"]).unflatten(-1, (c.index_n_heads, c.index_head_dim))
        q = frozen.fp4(rotate(q, cos[:, None], sin[:, None]), 32, "e8m0")
        weight = linear(x, w["attn.indexer.weights_proj.weight"]) * (c.index_head_dim**-0.5 * c.index_n_heads**-0.5)
        complete = (torch.arange(1, x.shape[1] + 1, device=x.device) // ratio)[None, :, None]

        def best(q, weight, complete):
            score = (torch.einsum("bshd,btd->bsht", q, keys).relu() * weight[..., None]).sum(2)
            score = score.masked_fill(torch.arange(count, device=x.device) >= complete, -torch.inf)
            found = score.topk(min(c.index_topk, count), -1).indices
            return torch.where(found < complete, found, -1)
        return in_parts(best, q, weight, complete)

    def experts(self, n, x):
        c, w, shape = self.config, self.layers[n], x.shape
        x = x.flatten(0, 1)
        raw = linear(x.to(common.WIDE), w["ffn.gate.weight"])
        with torch.no_grad():
            chosen = (F.softplus(raw).sqrt() + w["ffn.gate.bias"]).topk(c.num_experts_per_tok, -1).indices
        share = F.softplus(raw.gather(1, chosen)).sqrt()
        share = share / (share.sum(-1, keepdim=True) + 1e-20) * c.routed_scaling_factor
        rounded = frozen.fp8(x)
        order, rows, counts = common.by_expert(chosen, c.n_routed_experts)
        results = []
        for e, (tokens, part) in enumerate(zip(rounded[rows].split(counts), share.flatten()[order].split(counts))):
            if counts[e]:
                packed = {name: tuple(t[e] for t in w[f"ffn.experts.{name}"]) for name in ("w1", "w2", "w3")}
                results.append(swiglu(tokens, part, packed, c.swiglu_limit, lambda x, w: frozen.ExpertLinear.apply(x, *w)))
        total = torch.zeros_like(x, dtype=common.WIDE).index_add(0, rows, torch.cat(results).to(common.WIDE))
        dense = {name: w[f"ffn.shared_experts.{name}.weight"] for name in ("w1", "w2", "w3")}
        return (total + swiglu(rounded, None, dense, c.swiglu_limit, linear)).to(x.dtype).view(shape)

    def remember(self, n, copies, rows):
        """Add what the n-gram memory holds for the latest tokens, as far as it fits the current state."""
        c, w = self.config, self.layers[n]
        keys, value = linear(frozen.fp8(rows), w["engram.wkv.weight"]).to(common.WIDE).split((c.hc_mult * c.hidden_size, c.hidden_size), -1)
        keys, state = keys.unflatten(-1, (c.hc_mult, -1)), copies.to(common.WIDE)
        size = torch.rsqrt(state.square().mean(-1) + c.rms_norm_eps) * torch.rsqrt(keys.square().mean(-1) + c.rms_norm_eps)
        match = (state * (w["engram.q_weight"].to(common.WIDE) * w["engram.k_weight"]) * keys).sum(-1) * size * c.hidden_size**-0.5
        gate = torch.sigmoid(torch.copysign(match.abs().clamp_min(1e-6).sqrt(), match))
        return (state + gate[..., None] * value[..., None, :]).to(copies.dtype)

    def layer(self, n, adapter, copies, into, shared, rows, angles):
        c, w = self.config, self.layers[n]
        if rows is not None:
            copies = self.remember(n, copies, rows)
        next_into, out, across = mixing(copies, w, "attn", c)
        x = norm(collapse(copies, into), w["attn_norm.weight"], c.rms_norm_eps)
        x, shared = self.attention(n, x, adapter, shared, angles)
        copies = expand(x, copies, out, across)
        into, out, across = mixing(copies, w, "ffn", c)
        x = norm(collapse(copies, next_into), w["ffn_norm.weight"], c.rms_norm_eps)
        return expand(self.experts(n, x), copies, out, across), into, shared

    def losses(self, ids, labels):
        """The negative log-probability of each labelled token.

        Rows are padded on the right, which no real token can see. Only the pick among memory entries with
        exactly equal scores can change with the padding.
        """
        c, rows = self.config, self.engram.look_up(ids)
        x = F.embedding(ids.to(self.devices[0]), self.embed).to(common.NARROW)
        copies = x.unsqueeze(2).repeat(1, 1, c.hc_mult, 1)
        into = torch.zeros(copies.shape[:3], dtype=common.WIDE, device=x.device)
        into[..., 0] = 1
        angles = [rotary_angles(c, compressed, ids.shape[1]) for compressed in (False, True)]
        shared = (None, None, None)
        for n, device in enumerate(self.devices):
            copies, into, *shared = (None if t is None else common.move(t, device) for t in (copies, into, *shared))
            memory = rows[n].to(device) if n in rows else None
            adapter = self.adapters[n] if self.adapters else ()
            turn = angles[c.compress_ratios[n] > 0].to(device)
            copies, into, shared = common.forget(self.layer, n, adapter, copies, into, shared, memory, turn)
        targets = F.pad(labels[:, 1:], (0, 1), value=-100).to(device)
        x = norm(collapse(copies, into)[targets >= 0], self.norm, c.rms_norm_eps)
        return common.token_losses(x, self.head, targets[targets >= 0])

    def save(self, folder):
        """Write a checkpoint the server can load: `wo_a` in BF16, everything else as released.

        The server accepts unrounded `wo_a` only if no layer has a rounded one, so the draft layers change too.
        Files without `wo_a` are linked to the base checkpoint.
        """
        folder = Path(folder)
        folder.mkdir()
        for item in self.path.iterdir():
            if item.is_dir() and not item.name.startswith("."):
                shutil.copytree(item, folder / item.name)
            elif item.suffix != ".safetensors" and item.name != INDEX and not item.name.startswith("."):
                shutil.copyfile(item, folder / item.name)
        index, size = {}, 0
        for name, source in sorted(self.files.open.items()):
            names = [n for n in source.keys() if not n.endswith(".wo_a.scale")]
            if len(names) == len(source.keys()):
                (folder / name).symlink_to((self.path / name).resolve())
                size += sum((stop - start) for start, stop in offsets(self.path / name))
            else:
                tensors = {n: self.saved(n) if n.endswith(".wo_a.weight") else source.get_tensor(n) for n in names}
                save_file(tensors, folder / name, metadata=source.metadata())
                size += sum(t.nbytes for t in tensors.values())
            index.update(dict.fromkeys(names, name))
        (folder / INDEX).write_text(json.dumps({"metadata": {"total_size": size}, "weight_map": index}, indent=2))

    @torch.no_grad()
    def saved(self, name):
        if name.startswith("layers."):
            n = int(name.split(".")[1])
            return self.output_weight(n, *(self.adapters[n] if self.adapters else ())).flatten(0, 1).contiguous().cpu()
        weight, scale = self.files.raw(name), name.removesuffix("weight") + "scale"
        return frozen.unpack_fp8(weight, self.files.raw(scale)) if scale in self.files.where else weight


def offsets(path):
    """Where each tensor starts and stops inside a safetensors file."""
    with open(path, "rb") as file:
        header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
    return [entry["data_offsets"] for name, entry in header.items() if name != "__metadata__"]
