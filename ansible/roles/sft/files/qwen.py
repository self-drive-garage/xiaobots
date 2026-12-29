"""Qwen4-35B-A3B for training: every released weight stays frozen, and small adapters learn.

This is the text path of the Apache-licensed Transformers model (models/qwen4_moe), written for whole
sequences. It needs only PyTorch, so it runs in the serving image. Tensor names are those in the checkpoint.

The adapters change every projection of all attention layers. They are saved in the PEFT format, which
llama.cpp converts. It stores some projections as one and needs an adapter for both halves.
"""
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

import common
from common import in_parts, linear

TEXT = "model.language_model."
CHUNK = 64  # Tokens that linear attention solves together, as in the released code.


def read_config(path):
    raw = json.loads((Path(path) / "config.json").read_text())
    c = SimpleNamespace(**raw["text_config"])
    supported = {
        "model_type": raw["model_type"] == "qwen4_moe" and "quantization_config" not in raw,
        "hidden_act": c.hidden_act == "silu" and c.output_gate_type == "sigmoid",
        "attention_bias": not c.attention_bias,
        "norm_topk_prob": getattr(c, "norm_topk_prob", True),
        "indexer_kv_heads": c.indexer_kv_heads == 1,
        "one n-gram layer": len(c.ple_layer_ids) == 1,
        "separate output layer": not c.tie_word_embeddings,
    }
    wrong = [name for name, good in supported.items() if not good]
    if wrong:
        raise ValueError(f"This is not the unrounded Qwen4 layout the trainer supports: {', '.join(wrong)}")
    return c


def projections(c, n):
    """The attention projections of a layer, which get an adapter: name -> (outputs, inputs)."""
    d = c.hidden_size
    if c.layer_types[n] == "linear_attention":
        key, value = c.linear_num_key_heads * c.linear_key_head_dim, c.linear_num_value_heads * c.linear_value_head_dim
        shapes = {"in_proj_qkv": (2 * key + value, d), "in_proj_z": (value, d), "in_proj_a": (c.linear_num_value_heads, d),
                  "in_proj_b": (c.linear_num_value_heads, d), "out_proj": (d, value)}
        return {f"linear_attn.{name}": shape for name, shape in shapes.items()}
    heads, shared = c.num_attention_heads * c.head_dim, c.num_key_value_heads * c.head_dim
    shapes = {"q_proj": (2 * heads, d), "k_proj": (shared, d), "v_proj": (shared, d), "o_proj": (d, heads)}
    return {f"self_attn.{name}": shape for name, shape in shapes.items()}


def expected_tensors(c):
    """Every text tensor in the checkpoint except the n-gram memory: name -> shape."""
    d, copies, experts, inner, shared = c.hidden_size, c.hc_count, c.num_experts, c.moe_intermediate_size, c.shared_expert_intermediate_size

    def mixer(name):
        return {f"{name}.hc_norm.weight": (copies * d,), f"{name}.input_mix_weight_down.weight": (c.hc_lowrank, copies * d),
                f"{name}.input_mix_weight_up.weight": (copies * d, c.hc_lowrank)}
    tensors = {"lm_head.weight": (c.vocab_size, d), f"{TEXT}embed_tokens.weight": (c.vocab_size, d), **mixer(f"{TEXT}hyper_connection_mixer")}
    for n in range(c.num_hidden_layers):
        layer = {
            "mlp.gate.weight": (experts, d), "mlp.experts.gate_up_proj": (experts, 2 * inner, d), "mlp.experts.down_proj": (experts, d, inner),
            "mlp.shared_expert.gate_proj.weight": (shared, d), "mlp.shared_expert.up_proj.weight": (shared, d),
            "mlp.shared_expert.down_proj.weight": (d, shared), "mlp.shared_expert_gate.weight": (1, d),
        }
        for part in ("attn_hyper_connection", "mlp_hyper_connection"):
            layer |= mixer(part) | {f"{part}.block_inject_weight.weight": (copies, copies * d)}
        layer |= {f"{name}.weight": shape for name, shape in projections(c, n).items()}
        if c.layer_types[n] == "linear_attention":
            heads = (c.linear_num_value_heads,)
            layer |= {"linear_attn.A_log": heads, "linear_attn.dt_bias": heads, "linear_attn.norm.weight": (c.linear_value_head_dim,),
                      "linear_attn.conv1d.weight": (*projections(c, n)["linear_attn.in_proj_qkv"][:1], 1, c.linear_conv_kernel_dim)}
        else:
            index = (c.indexer_head_dim,)
            layer |= {"self_attn.q_norm.weight": (c.head_dim,), "self_attn.k_norm.weight": (c.head_dim,),
                      "self_attn.indexer.index_qk_proj.weight": ((c.indexer_n_heads + 1) * c.indexer_head_dim, d),
                      "self_attn.indexer.q_layernorm.weight": index, "self_attn.indexer.k_layernorm.weight": index}
        if n + 1 in c.ple_layer_ids:
            layer |= {"ple.key_proj.weight": (copies * d, c.ple_embed_dim), "ple.value_proj.weight": (d, c.ple_embed_dim),
                      "ple.conv1d.weight": (copies * d, 1, c.ple_conv_kernel_size),
                      **{f"ple.norm_{name}.weight": (copies * d,) for name in ("key", "query", "conv")}}
        tensors |= {f"{TEXT}layers.{n}.{name}": shape for name, shape in layer.items()}
    return tensors


class Files(common.Files):
    def __init__(self, path, config):
        super().__init__(path)
        self.expected, memory = expected_tensors(config), f"{TEXT}layers.{config.ple_layer_ids[0] - 1}.ple.ple_embedding."
        self.require(set(self.expected), lambda name: name.startswith(("mtp.", "model.visual.", memory)))

    def dense(self, name, device):
        return self.unrounded(name, self.expected[name]).to(device)

    def layer(self, n, device):
        prefix = f"{TEXT}layers.{n}."
        return {name.removeprefix(prefix): self.dense(name, device) for name in self.expected if name.startswith(prefix)}


class NGrams:
    """The n-gram memory. Its table holds 41 GB, so it stays on the host and only the needed rows move."""

    def __init__(self, files, config):
        self.config = c = config
        prefix = f"{TEXT}layers.{c.ple_layer_ids[0] - 1}.ple.ple_embedding."
        names = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
        self.multipliers, self.sizes, self.offsets = (files.raw(prefix + name) for name in names)
        self.tables = [files.raw(f"{prefix}ngram_embedding.shard_{n}.weight") for n in range(c.split_ngram_parts)]
        self.width = c.ple_embed_dim // len(self.sizes)
        shapes, rows = {t.shape for t in self.tables}, len(self.tables[0])
        if shapes != {(rows, self.width)} or rows * len(self.tables) < self.offsets[-1] + self.sizes[-1]:
            raise ValueError("The n-gram table does not have the expected shape")

    def rows(self, ids):
        """Hash the 2- and 3-grams that end at each token into table rows. They do not reach across an end-of-text token."""
        c, position = self.config, torch.arange(ids.shape[1])
        last_end = torch.where(ids == c.eos_token_id, position, -1).cummax(1).values
        available = position - F.pad(last_end, (1, 0), value=-1)[:, :-1] - 1
        mixed, columns = ids * self.multipliers[0], []
        for back in range(1, c.ngram_size):
            earlier = F.pad(ids, (back, 0), value=c.eos_token_id)[:, :ids.shape[1]]
            mixed = mixed ^ torch.where(available >= back, earlier, c.eos_token_id) * self.multipliers[back]
            columns.append(mixed[..., None] % self.sizes[(back - 1) * c.heads_per_ngram:back * c.heads_per_ngram])
        return torch.cat(columns, -1) + self.offsets

    def look_up(self, ids):
        rows = self.rows(ids)
        found, size = torch.empty(*rows.shape, self.width, dtype=self.tables[0].dtype), len(self.tables[0])
        for n in (rows // size).unique().tolist():
            here = rows // size == n
            found[here] = self.tables[n][rows[here] % size]
        return found.flatten(2)


def norm(x, weight, eps):
    """An RMS norm whose stored weight is the difference from one."""
    wide = x.to(common.WIDE)
    return (wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + eps) * (1 + weight.to(common.WIDE))).to(x.dtype)


def rotate(x, cos, sin):
    """Turn the first values of x, half against half, by the angle of their position."""
    size = cos.shape[-1]
    first, second = x[..., :size].to(common.WIDE), x[..., size:2 * size].to(common.WIDE)
    return torch.cat(((first * cos - second * sin).to(x.dtype), (second * cos + first * sin).to(x.dtype), x[..., 2 * size:]), -1)


def convolve(x, weight, spacing=1):
    """Mix each channel with its own recent past."""
    reach = (weight.shape[-1] - 1) * spacing
    y = F.conv1d(x.transpose(1, 2), weight.to(x.dtype), padding=reach, dilation=spacing, groups=len(weight))
    return F.silu(y[..., :x.shape[1]]).transpose(1, 2)


def delta_attention(q, k, v, fade, rate):
    """Linear attention with a memory matrix per head, which maps keys to values.

    Every token lets the memory fade, corrects what it holds for its key, and reads it with its query. The
    tokens of a chunk are solved together, so only the chunks have to follow one another.
    """
    length = q.shape[1]
    pad = -length % CHUNK
    q, k, v = (F.pad(t.to(common.WIDE).transpose(1, 2), (0, 0, 0, pad)).unflatten(2, (-1, CHUNK)) for t in (q, k, v))
    fade, rate = (F.pad(t.to(common.WIDE).transpose(1, 2), (0, pad)).unflatten(2, (-1, CHUNK)) for t in (fade, rate))
    q, k = (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6) for t in (q, k))
    q = q * q.shape[-1] ** -0.5
    total = fade.cumsum(-1)
    later = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device).triu(1)
    between = (total[..., :, None] - total[..., None, :]).masked_fill(later, -torch.inf).exp()
    written = rate[..., None] * k
    system = written @ k.mT * between
    solve = lambda right: torch.linalg.solve_triangular(system, right, upper=False, unitriangular=True)
    new, known = solve(rate[..., None] * v), solve(written * total.exp()[..., None])
    near, far = q @ k.mT * between, q * total.exp()[..., None]
    k = k * (total[..., -1:] - total).exp()[..., None]
    memory, results = torch.zeros(*k.shape[:2], k.shape[-1], v.shape[-1], dtype=k.dtype, device=k.device), []
    for n in range(q.shape[2]):
        correction = new[:, :, n] - known[:, :, n] @ memory
        results.append(far[:, :, n] @ memory + near[:, :, n] @ correction)
        memory = memory * total[:, :, n, -1, None, None].exp() + k[:, :, n].mT @ correction
    return torch.stack(results, 2).flatten(2, 3)[:, :, :length].transpose(1, 2)


def attend(q, places, k, v):
    """Each query sees only its own places (-1 is none)."""
    seen = torch.zeros(*places.shape[:2], k.shape[1] + 1, dtype=torch.bool, device=q.device)
    seen = seen.scatter_(-1, torch.where(places < 0, k.shape[1], places), True)[..., :-1]
    k, v = (t.repeat_interleave(q.shape[2] // t.shape[2], 2).transpose(1, 2) for t in (k, v))
    return F.scaled_dot_product_attention(q.transpose(1, 2), k, v, attn_mask=seen[:, None]).transpose(1, 2)


class Qwen:
    """The frozen model, with a trainable adapter for every attention projection if rank > 0."""

    output = "adapter"

    def __init__(self, path, tokenizer, devices, rank=0, seed=0):
        self.path, self.config, self.rank = Path(path), read_config(path), rank
        c, files = self.config, Files(path, self.config)
        self.devices = common.spread(c.num_hidden_layers, devices)
        with ThreadPoolExecutor(8) as pool:
            self.layers = list(pool.map(files.layer, range(c.num_hidden_layers), self.devices))
        self.embed = files.dense(f"{TEXT}embed_tokens.weight", self.devices[0])
        last = f"{TEXT}hyper_connection_mixer."
        self.last = {name.removeprefix(TEXT): files.dense(name, self.devices[-1]) for name in files.expected if name.startswith(last)}
        self.head = files.dense("lm_head.weight", self.devices[-1]).to(common.WIDE)
        self.ngrams = NGrams(files, c)
        random = torch.Generator().manual_seed(seed)
        self.adapters = [{name: common.new_adapter(rank, inputs, outputs, random, device) for name, (outputs, inputs) in projections(c, n).items()}
                         for n, device in enumerate(self.devices) if rank]

    @staticmethod
    def check(path, tokenizer, sequences):
        """Test the files without a GPU, and return the bytes a candidate needs. The look-ups also bring the table rows into the page cache."""
        config = read_config(path)
        ngrams = NGrams(Files(path, config), config)
        for ids in sequences:
            ngrams.look_up(torch.tensor([ids]))
        return 2**30  # More than an adapter takes.

    def parameters(self):
        return {f"layers.{n}.{name}.{half}": t for n, layer in enumerate(self.adapters)
                for name, pair in layer.items() for half, t in zip("ab", pair)}

    def project(self, n, name, x):
        y = linear(x, self.layers[n][f"{name}.weight"])
        if self.adapters:
            a, b = self.adapters[n][name]
            y = (y.to(common.WIDE) + common.SCALE * F.linear(F.linear(x.to(common.WIDE), a), b)).to(x.dtype)
        return y

    def mix(self, weights, part, copies):
        """Combine the parallel residual copies into one input. Also return them normalized."""
        c = self.config
        normed = norm(copies, weights[f"{part}.hc_norm.weight"].view(c.hc_count, -1), c.rms_norm_eps)
        share = F.silu(linear(normed.flatten(2), weights[f"{part}.input_mix_weight_down.weight"]) / c.hc_count)
        share = linear(share, weights[f"{part}.input_mix_weight_up.weight"]).sigmoid().view_as(normed)
        return (share * normed).mean(2), normed

    def residual(self, n, part, copies, block):
        """Run a block on the combined copies and add its output to each copy with its own strength."""
        x, normed = self.mix(self.layers[n], part, copies)
        strength = linear(normed.flatten(2), self.layers[n][f"{part}.block_inject_weight.weight"]) / self.config.hc_count
        return copies + common.forget(block, x)[:, :, None] * (2 * strength.sigmoid())[..., None]

    def linear_attention(self, n, x):
        c, w = self.config, self.layers[n]
        key, value = c.linear_num_key_heads * c.linear_key_head_dim, c.linear_num_value_heads * c.linear_value_head_dim
        mixed = convolve(self.project(n, "linear_attn.in_proj_qkv", x), w["linear_attn.conv1d.weight"])
        q, k, v = mixed.split((key, key, value), -1)
        repeats = c.linear_num_value_heads // c.linear_num_key_heads
        q, k = (t.unflatten(-1, (-1, c.linear_key_head_dim)).repeat_interleave(repeats, 2) for t in (q, k))
        rate = self.project(n, "linear_attn.in_proj_b", x).to(common.WIDE).sigmoid()
        fade = F.softplus(self.project(n, "linear_attn.in_proj_a", x).to(common.WIDE) + w["linear_attn.dt_bias"])
        fade = -w["linear_attn.A_log"].to(common.WIDE).exp() * fade
        y = delta_attention(q, k, v.unflatten(-1, (-1, c.linear_value_head_dim)), fade, rate)
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + c.rms_norm_eps) * w["linear_attn.norm.weight"]
        gate = self.project(n, "linear_attn.in_proj_z", x).to(common.WIDE).sigmoid()
        return self.project(n, "linear_attn.out_proj", (y.flatten(2) * gate).to(x.dtype))

    def full_attention(self, n, x, angles):
        c, w = self.config, self.layers[n]
        cos, sin = angles.cos()[:, None], angles.sin()[:, None]
        q, gate = self.project(n, "self_attn.q_proj", x).unflatten(-1, (c.num_attention_heads, -1)).chunk(2, -1)
        k, v = (self.project(n, f"self_attn.{name}_proj", x).unflatten(-1, (c.num_key_value_heads, -1)) for name in "kv")
        q = rotate(norm(q, w["self_attn.q_norm.weight"], c.rms_norm_eps), cos, sin)
        k = rotate(norm(k, w["self_attn.k_norm.weight"], c.rms_norm_eps), cos, sin)
        y = in_parts(lambda q, places: attend(q, places, k, v), q, self.search(w, x, cos, sin))
        return self.project(n, "self_attn.o_proj", (y * gate.sigmoid()).flatten(2))

    @torch.no_grad()
    def search(self, w, x, cos, sin):
        """Choose the tokens each query may read: the best groups of four, and the unfinished group. A choice has no gradient."""
        c, size, length = self.config, self.config.indexer_compress_ratio, x.shape[1]
        mixed = linear(x, w["self_attn.indexer.index_qk_proj.weight"]).unflatten(-1, (-1, c.indexer_head_dim))
        q = rotate(norm(mixed[:, :, :-1], w["self_attn.indexer.q_layernorm.weight"], c.rms_norm_eps), cos, sin).to(common.WIDE)
        count = length // size
        groups = mixed[:, :count * size, -1].to(common.WIDE).unflatten(1, (-1, size)).mean(2).to(x.dtype)
        starts = slice(0, count * size, size)
        k = rotate(norm(groups, w["self_attn.indexer.k_layernorm.weight"], c.rms_norm_eps), cos[starts, 0], sin[starts, 0]).to(common.WIDE)
        position = torch.arange(length, device=x.device)
        complete = ((position + 1) // size)[None, :, None]
        inside = torch.arange(size, device=x.device)

        def best(q, complete):
            score = torch.einsum("bshd,btd->bsht", q, k).relu().sum(2)
            score = score.masked_fill(torch.arange(count, device=x.device) >= complete, -torch.inf)
            found = score.topk(min(c.indexer_budget // size, count), -1).indices
            return torch.where(found < complete, found, -1)
        found = in_parts(best, q, complete)
        found = torch.where(found[..., None] < 0, -1, found[..., None] * size + inside).flatten(2)
        tail = complete * size + inside[:-1]
        tail = torch.where(tail <= position[:, None], tail, -1).expand(len(x), -1, -1)
        return torch.cat((found, tail), -1)

    def experts(self, n, x):
        c, w, shape = self.config, self.layers[n], x.shape
        x = x.flatten(0, 1)
        share, chosen = linear(x, w["mlp.gate.weight"]).to(common.WIDE).softmax(-1).topk(c.num_experts_per_tok, -1)
        share = share / share.sum(-1, keepdim=True)
        order, rows, counts = common.by_expert(chosen, c.num_experts)
        results = []
        for e, tokens in enumerate(x[rows].split(counts)):
            if counts[e]:
                gate, up = linear(tokens, w["mlp.experts.gate_up_proj"][e]).chunk(2, -1)
                results.append(linear(F.silu(gate) * up, w["mlp.experts.down_proj"][e]))
        results = torch.cat(results).to(common.WIDE) * share.flatten()[order][:, None]
        total = torch.zeros_like(x, dtype=common.WIDE).index_add(0, rows, results)
        gate, up, down = (w[f"mlp.shared_expert.{name}_proj.weight"] for name in ("gate", "up", "down"))
        always = linear(x, w["mlp.shared_expert_gate.weight"]).sigmoid() * linear(F.silu(linear(x, gate)) * linear(x, up), down)
        return (total + always).to(x.dtype).view(shape)

    def remember(self, n, copies, rows):
        """Add what the n-gram memory holds for the latest tokens, as far as it fits the current state."""
        c, w = self.config, self.layers[n]
        normed = lambda x, name: norm(x, w[f"ple.norm_{name}.weight"].view(c.hc_count, -1), c.rms_norm_eps).to(common.WIDE)
        rows = rows.to(common.WIDE)
        keys = normed(linear(rows, w["ple.key_proj.weight"]).unflatten(-1, (c.hc_count, -1)), "key")
        match = (keys * normed(copies, "query")).sum(-1, keepdim=True) * c.hidden_size**-0.5
        gate = torch.sigmoid(match.abs().clamp_min(1e-6).sqrt() * match.sign())
        value = gate * linear(rows, w["ple.value_proj.weight"])[:, :, None]
        recent = convolve(normed(value, "conv").flatten(2), w["ple.conv1d.weight"], c.ngram_size)
        return (copies + value + recent.view_as(value)).to(copies.dtype)

    def layer(self, n, copies, rows, angles):
        if rows is not None:
            copies = common.forget(self.remember, n, copies, rows)
        attention = (lambda x: self.linear_attention(n, x)) if self.config.layer_types[n] == "linear_attention" else (lambda x: self.full_attention(n, x, angles))
        copies = self.residual(n, "attn_hyper_connection", copies, attention)
        return self.residual(n, "mlp_hyper_connection", copies, lambda x: self.experts(n, x))

    def losses(self, ids, labels):
        """The negative log-probability of each labelled token. Rows are padded on the right, which no real token can see."""
        c, rows = self.config, self.ngrams.look_up(ids)
        x = F.embedding(ids.to(self.devices[0]), self.embed).to(common.NARROW)
        copies = x[:, :, None].repeat(1, 1, c.hc_count, 1)
        size = int(c.head_dim * c.rope_parameters["partial_rotary_factor"])
        speed = 1.0 / c.rope_parameters["rope_theta"] ** (torch.arange(0, size, 2, dtype=common.WIDE) / size)
        angles = torch.outer(torch.arange(ids.shape[1]), speed)
        for n, device in enumerate(self.devices):
            memory = rows.to(device) if n + 1 in c.ple_layer_ids else None
            copies = common.forget(self.layer, n, common.move(copies, device), memory, angles.to(device))
        targets = F.pad(labels[:, 1:], (0, 1), value=-100).to(device)
        x = self.mix(self.last, "hyper_connection_mixer", copies)[0][targets >= 0]
        return common.token_losses(x, self.head, targets[targets >= 0])

    def save(self, folder):
        """Write a PEFT adapter."""
        folder = Path(folder)
        folder.mkdir()
        save_file({saved_name(name): t.detach().contiguous().cpu() for name, t in self.parameters().items()},
                  folder / "adapter_model.safetensors", metadata={"format": "pt"})
        modules = sorted({name.split(".")[-1] for n in range(self.config.num_hidden_layers) for name in projections(self.config, n)})
        (folder / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": "Qwen/Qwen4-35B-A3B", "inference_mode": True,
            "r": self.rank, "lora_alpha": common.SCALE * self.rank, "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False,
            "target_modules": modules}, indent=2))

    @classmethod
    def saved_candidate(cls, path, folder, tokenizer, devices):
        config, saved = json.loads((Path(folder) / "adapter_config.json").read_text()), load_file(Path(folder) / "adapter_model.safetensors")
        model = cls(path, tokenizer, devices, config["r"])
        parameters = {saved_name(name): p for name, p in model.parameters().items()}
        if set(parameters) != set(saved) or config["lora_alpha"] != common.SCALE * config["r"]:
            raise ValueError("The saved adapter does not fit this model")
        with torch.no_grad():
            for name, p in parameters.items():
                p.copy_(saved[name])
        return model


def saved_name(name):
    """layers.0.linear_attn.out_proj.a -> the name that PEFT gives this half of the adapter"""
    return f"base_model.model.{TEXT}{name[:-2]}.lora_{name[-1].upper()}.weight"
