"""Random miniatures of both released checkpoints, with their tensor names, number types and blocks, and the tests both models must pass."""
import json
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

import common
import deepseek
import frozen
import qwen

DEEPSEEK = {
    "vocab_size": 288, "hidden_size": 64, "num_hidden_layers": 6, "num_attention_heads": 4, "head_dim": 32, "q_lora_rank": 32,
    "qk_rope_head_dim": 16, "o_groups": 2, "o_lora_rank": 32, "sliding_window": 8, "rms_norm_eps": 1e-20,
    "moe_intermediate_size": 32, "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1,
    "scoring_func": "sqrtsoftplus", "norm_topk_prob": True, "routed_scaling_factor": 1.5, "swiglu_limit": 10.0,
    "rope_theta": 10000, "compress_rope_theta": 160000,
    "rope_scaling": {"rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 65536},
    "compress_ratios": [0, 2, 2, 1, 1, 1], "kv_source_layer_ids": [1, 3], "index_source_layer_ids": [1, 3, 5],
    "index_n_heads": 2, "index_head_dim": 32, "index_topk": 8, "candidate_topk_blocks": 2048, "candidate_block_size": 8,
    "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
    "engram_layer_ids": [1, 3], "engram_num_embeddings": [240, 306], "engram_max_ngram_size": 3, "engram_vocab_size": 50,
    "engram_n_heads": 2, "engram_head_dim": 64, "engram_pad_token_id": 2,
}
DEEPSEEK_CONFIG = {
    "model_type": "deepseek_v41",
    "quantization_config": {"weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
}
DEEPSEEK_ENCODING = '''
def encode_messages(messages, thinking_mode):
    text = "<bos>"
    for number, message in enumerate(messages):
        if message["role"] == "assistant":
            reasoning = message.get("reasoning_content", "") if number == len(messages) - 1 or "tools" in messages[0] else ""
            calls = "".join(str(call["function"]) for call in message.get("tool_calls") or [])
            text += "<assistant><think>" * (thinking_mode == "thinking") + reasoning + "</think>" + message["content"] + calls + "<｜end▁of▁sentence｜>"
        else:
            text += f"<{message['role']}>" + str(message.get("tools", "")) + message["content"]
    if messages[-1]["role"] != "assistant":
        text += "<assistant><think>" * (thinking_mode == "thinking") + "</think>" * (thinking_mode != "thinking")
    return text


def tokenize_prompt(prompt, tokenizer):
    return tokenizer.encode(prompt, add_special_tokens=False)
'''
QWEN = {
    "vocab_size": 288, "hidden_size": 64, "num_hidden_layers": 6, "layer_types": ["linear_attention", "linear_attention", "full_attention"] * 2,
    "hidden_act": "silu", "output_gate_type": "sigmoid", "attention_bias": False, "tie_word_embeddings": False, "rms_norm_eps": 1e-6,
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_value_head_dim": 16,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
    "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 16, "indexer_budget": 16, "indexer_compress_ratio": 4,
    "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
    "hc_count": 4, "hc_lowrank": 16, "eos_token_id": 2,
    "ple_layer_ids": [2], "ple_embed_dim": 64, "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 2,
    "ngram_vocab_size_base": 100, "make_ngram_vocab_size_divisible_by": 16, "split_ngram_parts": 4,
}
QWEN_TOKENIZER = '''
from transformers import PreTrainedTokenizerFast


class SmallTokenizer(PreTrainedTokenizerFast):
    pass


class Qwen4ChatEncoder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def render_tokens(self, messages, tools, reasoning_effort, add_generation_prompt):
        text = f"<system>{tools}<|im_end|>" if tools else ""
        for message in messages:
            reasoning = f"<think>{message.get('reasoning_content', '')}</think>" if message["role"] == "assistant" else ""
            calls = "".join(str(call["function"]) for call in message.get("tool_calls") or [])
            text += f"<{message['role']}>{reasoning}{message['content']}{calls}<|im_end|>"
        if add_generation_prompt:
            text += "<assistant><think>" + "</think>" * (reasoning_effort == "off")
        return self.tokenizer.encode(text, add_special_tokens=False)
'''


def fp8(weight):
    blocks = weight.unflatten(1, (-1, 32)).unflatten(0, (-1, 32))
    scale = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax((1, 3)) / 448)))
    return (blocks / scale[:, None, :, None]).view_as(weight).to(torch.float8_e4m3fn), scale.to(torch.float8_e8m0fnu)


def random_tensor(kind, shape):
    """Values of about 1 / sqrt(inputs), stored as DeepSeek's released files store them."""
    if kind == "float":
        return {"weight": (torch.randn(shape) * shape[-1] ** -0.5 if len(shape) == 2 else torch.rand(shape) + 0.5).bfloat16()}
    if kind == "fp8":
        return dict(zip(("weight", "scale"), fp8(torch.randn(shape) * shape[1] ** -0.5)))
    scale = torch.exp2(torch.randint(-6, -3, (shape[0], shape[1] // 32)).float())
    if kind == "table":
        return {"weight": torch.randn(shape).to(torch.float8_e4m3fn), "scale": scale.to(torch.float8_e8m0fnu)}
    return {"weight": torch.randint(-128, 128, (shape[0], shape[1] // 2), dtype=torch.int8), "scale": scale.to(torch.float8_e8m0fnu)}


def write_tokenizer(folder, end, **config):
    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    special = ["<bos>", end, "<pad>", "<system>", "<user>", "<assistant>", "<tool>", "<think>", "</think>"]
    tokenizer = Tokenizer(models.BPE({text: n for n, text in enumerate(special + letters)}, []))
    tokenizer.add_special_tokens([AddedToken(text, special=True, normalized=False) for text in special])
    tokenizer.pre_tokenizer, tokenizer.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<bos>", "eos_token": end, "pad_token": "<pad>", **config}))


def write_tensors(folder, files):
    for name, tensors in files.items():
        save_file(tensors, folder / name, metadata={"format": "pt"})
    weight_map = {tensor: name for name, tensors in files.items() for tensor in tensors}
    size = sum(t.nbytes for tensors in files.values() for t in tensors.values())
    (folder / common.INDEX).write_text(json.dumps({"metadata": {"total_size": size}, "weight_map": weight_map}))


def write_deepseek(folder, seed=0):
    from transformers import AutoTokenizer
    folder = Path(folder)
    (folder / "encoding").mkdir(parents=True)
    (folder / "encoding/encoding.py").write_text(DEEPSEEK_ENCODING)
    write_tokenizer(folder, "<｜end▁of▁sentence｜>", tokenizer_class="PreTrainedTokenizerFast")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    text = {**DEEPSEEK, "engram_compressed_vocab_size": deepseek.Engram.merge_similar_tokens(tokenizer)[1]}
    (folder / "config.json").write_text(json.dumps({**DEEPSEEK_CONFIG, "text_config": text}))
    torch.manual_seed(seed)
    files = {}
    draft = {f"mtp.{n}.attn.wo_a.weight": ("fp8", (64, 64)) for n in range(2)}
    other = {"vision.patch.weight": ("float", (8, 8)), "layers.0.ffn.gate.bias_vl": ("float", (8,)), **draft}
    for name, (kind, shape) in {**deepseek.expected_tensors(deepseek.read_config(folder)), **other}.items():
        part = name.split(".")
        file = "table" if kind == "table" else f"{part[0]}-{part[1]}" if part[0] in ("layers", "mtp") else part[0]
        stem = name.removesuffix(".weight")
        for leaf, tensor in random_tensor(kind, shape).items():
            files.setdefault(f"model-{file}.safetensors", {})[f"{stem}.{leaf}" if stem != name else name] = tensor
    write_tensors(folder, files)
    return folder


def write_qwen(folder, seed=0):
    folder = Path(folder)
    folder.mkdir(parents=True)
    (folder / "tokenization_small.py").write_text(QWEN_TOKENIZER)
    write_tokenizer(folder, "<|im_end|>", tokenizer_class="SmallTokenizer", auto_map={"AutoTokenizer": [None, "tokenization_small.SmallTokenizer"]})
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "text_config": QWEN}))
    torch.manual_seed(seed)
    memory, sizes = f"{qwen.TEXT}layers.1.ple.ple_embedding.", torch.tensor([101, 103, 107, 109])
    table = {f"{memory}ngram_embedding.shard_{n}.weight": torch.randn(108, 16).bfloat16() for n in range(4)}
    rest = {f"{memory}layer_multipliers": torch.tensor([3571, 7919, 104729]), f"{memory}ngram_heads_vocab_sizes": sizes,
            f"{memory}ngram_heads_offsets": sizes.cumsum(0) - sizes, "mtp.norm.weight": torch.zeros(64), "model.visual.norm.weight": torch.zeros(8)}
    for name, shape in qwen.expected_tensors(qwen.read_config(folder)).items():
        if name.endswith("A_log"):
            tensor = torch.empty(shape).uniform_(0.01, 16).log()
        elif name.endswith(("dt_bias", "linear_attn.norm.weight")):
            tensor = 1 + 0.1 * torch.randn(shape)
        else:
            tensor = torch.randn(shape) * (shape[-1] ** -0.5 if len(shape) > 1 else 0.1)
        rest[name] = tensor.bfloat16()
    write_tensors(folder, {"model-table.safetensors": table, "model-rest.safetensors": rest})
    return folder


@contextmanager
def exact(rounding=False):
    """Calculate in FP64, without the rounding steps of the released arithmetic unless they are asked for."""
    steps = {} if rounding else {"fp8": lambda x: x, "fp4": lambda x, *rest: x}
    with mock.patch.multiple(common, NARROW=torch.float64, WIDE=torch.float64), mock.patch.dict(vars(frozen), steps):
        yield


def sentences():
    torch.manual_seed(1)
    ids = torch.randint(9, 265, (2, 61))
    labels = ids.clone()
    labels[0, :5] = labels[1, 40:] = -100
    ids[1, 40:] = 2
    return ids, labels


class ModelTests:
    """What must hold for both models. A test case sets Model, path, tokenizer and the setting that limits what attention may read."""

    def model(self, path=None, rank=0, learned=False):
        model = self.Model(path or self.path, self.tokenizer, ["cpu", "cpu"], rank)
        if learned:
            for name, parameter in model.parameters().items():
                if name.endswith(".b"):
                    torch.nn.init.normal_(parameter, std=0.02)
        return model

    def test_every_adapter_gradient_matches_finite_differences(self):
        with exact():
            model, step = self.model(rank=4, learned=True), 1e-7  # Small enough not to change any discrete choice.
            model.losses(*sentences()).sum().backward()
            for name, parameter in model.parameters().items():
                direction = torch.randn_like(parameter)
                with torch.no_grad():
                    ends = []
                    for sign in (1, -2):
                        parameter += sign * step * direction
                        ends.append(model.losses(*sentences()).sum().item())
                    parameter += step * direction
                slope = (parameter.grad * direction).sum().item()
                self.assertAlmostEqual((ends[0] - ends[1]) / (2 * step) / slope, 1, delta=1e-4, msg=name)

    def test_every_layer_gets_its_input_by_way_of_the_host(self):
        class Tensor:
            device, stops = torch.device("cuda:0"), []

            def to(self, device):
                self.stops.append(str(device))
                return self

        common.move(Tensor(), torch.device("cuda:1"))
        self.assertEqual(Tensor.stops, ["cpu", "cuda:1"])
        with mock.patch.object(common, "move", wraps=common.move) as move, torch.no_grad():
            self.model().losses(*sentences())
        moved = [call.args[0] for call in move.call_args_list]
        self.assertEqual(sum(t.shape == (2, 61, 4, 64) for t in moved), 6)  # The parallel copies of the state, once per layer.

    def test_padding_and_memory_limits_change_nothing(self):
        ids, labels = sentences()
        with exact(), torch.no_grad():
            model = self.model()
            setattr(model.config, self.reading_limit, 1000)  # Read everything, so that no tie has to be broken.
            together = model.losses(ids, labels)
            alone = torch.cat([model.losses(ids[:1], labels[:1]), model.losses(ids[1:, :40], labels[1:, :40])])
            with mock.patch.object(common, "PART", 16):
                parts = model.losses(ids, labels)
        torch.testing.assert_close(together, alone)
        torch.testing.assert_close(together, parts)

    def test_a_checkpoint_with_other_tensors_is_refused(self):
        index = json.loads((self.path / common.INDEX).read_text())["weight_map"]
        broken = self.path.with_name("broken")
        broken.mkdir()
        for file in {*index.values(), "config.json"}:
            (broken / file).symlink_to(self.path / file)
        known = next(name for name in index if "layers.4" in name)
        for name, weight_map in ((known, {key: file for key, file in index.items() if key != known}), (f"{known}.new", {**index, f"{known}.new": index[known]})):
            (broken / common.INDEX).write_text(json.dumps({"weight_map": weight_map}))
            with self.assertRaisesRegex(ValueError, name):
                self.model(broken)
