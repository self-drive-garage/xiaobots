"""Real native-weight SFT primitives for DeepSeek V4.1.

The model loader is intentionally lazy: CPU unit tests need only PyTorch, while
the training runtime uses the pinned SGLang image and vendored DeepSeek PR code.
"""
import json
import os
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from native_training import LoRALinear
from streamed_experts import pack_mxfp4, unpack_mxfp4

_LORA_TARGETS = (
    "q_a_proj", "kv_proj", "q_b_proj", "o_a_proj", "o_b_proj",
    "shared_experts.gate_proj", "shared_experts.up_proj", "shared_experts.down_proj",
)
_FP4_LEVELS = (0.0, .5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequant_fp4(packed, scales, shape):
    """Decode signed E2M1 pairs and UE8M0 scales without an FP32 master on GPU."""
    if len(shape) != 2:
        raise ValueError("FP4 buckets are two-dimensional")
    packed = packed.to(dtype=torch.uint8)
    groups = scales.shape[-1]
    width = packed.shape[-1] // groups
    if width < 1 or packed.shape[-1] != groups * width:
        raise ValueError("Packed FP4 and scale shapes disagree")
    codes = torch.empty((*packed.shape[:-1], groups, width * 2),
                        dtype=torch.uint8, device=packed.device)
    view = packed.reshape(*packed.shape[:-1], groups, width)
    codes[..., 0::2] = view & 15
    codes[..., 1::2] = view >> 4
    levels = torch.tensor(_FP4_LEVELS, dtype=torch.float32, device=packed.device)
    magnitude = levels[codes.long() & 7]
    signs = torch.where((codes & 8) != 0, -1., 1.).to(magnitude.dtype)
    if scales.dtype == torch.uint8:
        scale = torch.exp2(scales.float() - 127)
    else:
        # Some loaders preserve E8M0 as float bytes; others decode the value.
        raw_scale = scales.float()
        exponent_layout = (not str(scales.dtype).startswith("torch.float8_e8m0")
                           and raw_scale.numel() > 0 and float(raw_scale.max()) > 16
                           and bool(torch.equal(raw_scale, raw_scale.round())))
        scale = torch.exp2(raw_scale - 127) if exponent_layout else raw_scale
    return (signs * magnitude * scale.unsqueeze(-1)).reshape(*shape[:-1], -1)[:, :shape[1]]


def supervised_example(tokenizer, messages, max_tokens):
    """Tokenize one conversation and supervise only its final answer plus EOS."""
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("The final message must be the assistant correction")
    def token_ids(encoded):
        if hasattr(encoded, "keys") and "input_ids" in encoded:
            encoded = encoded["input_ids"]
        if hasattr(encoded, "ids"):
            encoded = encoded.ids
        if not isinstance(encoded, (list, tuple)):
            raise ValueError("Chat template did not return token IDs")
        ids = []
        for item in encoded:
            if hasattr(item, "ids"):
                item = item.ids
            if isinstance(item, (list, tuple)):
                ids.extend(int(value) for value in item)
            else:
                ids.append(int(item))
        return ids

    prompt = token_ids(tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True
    ))
    complete = token_ids(tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False
    ))
    if complete[:len(prompt)] != prompt:
        raise ValueError("Chat template does not preserve the supervised prompt prefix")
    answer = complete[len(prompt):]
    if not answer:
        raise ValueError("The final assistant answer has no tokens")
    eos = getattr(tokenizer, "eos_token_id", 1)
    if eos is not None and answer[-1] != eos:
        answer = [*answer, eos]
    ids = [*prompt, *answer]
    if len(ids) > max_tokens:
        raise ValueError(f"Example needs {len(ids)} tokens, above the {max_tokens} limit")
    return ids, [-100] * len(prompt) + answer


def _dequant_dense(module):
    """Return a trainable BF16/FP32 weight, preserving native block scales."""
    weight = module.weight
    if weight.dtype != torch.float8_e4m3fn:
        return weight.detach().clone()
    value = weight.float()
    scale = getattr(module, "weight_scale_inv", None)
    if scale is None:
        return value
    raw_scale_dtype = scale.dtype
    scale = scale.to(device=value.device, dtype=torch.float32)
    if raw_scale_dtype == torch.uint8:
        scale = torch.exp2(scale - 127)
    elif (not str(raw_scale_dtype).startswith("torch.float8_e8m0")
          and scale.numel() and float(scale.max()) > 16
          and bool(torch.equal(scale, scale.round()))):
        scale = torch.exp2(scale - 127)
    if scale.ndim == 0:
        return value * scale
    if scale.shape == weight.shape:
        return value * scale
    if weight.ndim == 2 and scale.shape == (weight.shape[0], weight.shape[1] // 32):
        return value * scale.repeat_interleave(32, dim=1)
    if weight.ndim == 3 and scale.shape == (*weight.shape[:2], weight.shape[2] // 32):
        return value * scale.repeat_interleave(32, dim=2)
    raise ValueError(f"Unsupported native FP8 scale shape: {tuple(scale.shape)}")


class GroupedProjection(nn.Module):
    """DeepSeek's block-diagonal [groups, out, in] projection."""

    def __init__(self, weight, bias=None):
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias) if bias is not None else None

    def forward(self, x):
        result = torch.einsum("goi,...gi->...go", self.weight, x)
        if self.bias is not None:
            result = result + self.bias
        return result


def _projection(weight, bias=None, trainable=False):
    if weight.ndim == 2:
        module = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
        with torch.no_grad():
            module.weight.copy_(weight)
            if bias is not None:
                module.bias.copy_(bias)
    elif weight.ndim == 3:
        module = GroupedProjection(weight, bias)
    else:
        raise ValueError("Expected a dense or grouped projection")
    module.weight.requires_grad_(trainable)
    return module


def merge_lora(wrapped):
    """Materialize only one adapted projection, never the frozen backbone."""
    if not isinstance(wrapped, LoRALinear):
        raise TypeError("merge_lora expects a LoRALinear wrapper")
    base = wrapped.base
    weight = _dequant_dense(base).float()
    if wrapped.grouped:
        delta = torch.einsum("gor,gri->goi", wrapped.B.float(), wrapped.A.float())
    else:
        delta = wrapped.B.float() @ wrapped.A.float()
    merged = (weight + wrapped.scale * delta).to(base.weight.dtype)
    if merged.dtype == torch.float8_e4m3fn:
        merged = merged.bfloat16()
    bias = getattr(base, "bias", None)
    return _projection(merged, None if bias is None else bias.detach().clone())


def _expert_math(x, route, native):
    """Reference DeepSeek clamped SwiGLU, with routing before down projection."""
    w1, w3, w2 = native["w1"], native["w3"], native["w2"]
    intermediate = w1.shape[0]
    gate = F.linear(x, w1).float()
    up = F.linear(x, w3).float()
    up = up.clamp(-10., 10.)
    gate = gate.clamp(max=10.)
    current = (F.silu(gate) * up * route.float()).to(x.dtype)
    return F.linear(current, w2)


class ExpertComputation(torch.autograd.Function):
    """Recompute one expert in backward instead of retaining every FP4 bucket."""

    @staticmethod
    def forward(ctx, x, route, key, stream, provider):
        native = provider(key)
        output = _expert_math(x, route, native)
        ctx.save_for_backward(x, route)
        ctx.key = key
        ctx.stream = stream
        ctx.provider = provider
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, route = ctx.saved_tensors
        native = {
            name: value.detach().clone().requires_grad_(True)
            for name, value in ctx.provider(ctx.key).items()
        }
        local_x = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            output = _expert_math(local_x, route, native)
            gradients = torch.autograd.grad(
                output, (local_x, *native.values()), grad_output, create_graph=False
            )
        for (name, _), gradient in zip(native.items(), gradients[1:]):
            ctx.stream.submit(f"{ctx.key}.{name}", gradient.detach().cpu().numpy())
        return gradients[0], None, None, None, None


def _native_classes():
    """Load the pinned PR implementation as part of Transformers' package."""
    import importlib.util
    import sys
    import transformers.models

    name = "transformers.models.deepseek_v41"
    if name not in sys.modules:
        root = Path(__file__).resolve().parent / "deepseek_v41"
        spec = importlib.util.spec_from_file_location(
            name, root / "__init__.py", submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        setattr(transformers.models, "deepseek_v41", module)
        spec.loader.exec_module(module)
        from deepseek_v41_conversion import register_deepseek_v41_conversion
        register_deepseek_v41_conversion()
    from transformers.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41Config
    from transformers.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM
    return DeepseekV41Config, DeepseekV41ForCausalLM


def native_device_map(num_layers=40, num_gpus=8):
    """Balance actual packed decoder layers after host-side native conversion."""
    if num_gpus < 1 or num_layers % num_gpus:
        raise ValueError("Native layer count must be divisible by the GPU count")
    devices = {f"model.layers.{layer}": layer % num_gpus for layer in range(num_layers)}
    devices.update({
        "model.embed_tokens": 0,
        "model.norm": 0,
        "lm_head": 0,
        "model.engram_tables": "cpu",
    })
    return devices


def load_native_model(base, mode):
    """Load the released mixed-native checkpoint without dequantizing experts."""
    if mode not in {"lora", "dense", "streamed"}:
        raise ValueError(f"Unknown native training mode: {mode}")
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as error:
        raise RuntimeError("Native SFT requires the pinned SGLang image") from error
    config_class, model_class = _native_classes()
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    config = config_class.from_pretrained(base, local_files_only=True)
    loaded = model_class.from_pretrained(
        base,
        config=config,
        dtype="bfloat16",
        local_files_only=True,
        output_loading_info=True,
    )
    model, loading = loaded
    missing = list(loading.get("missing_keys", []))
    unexpected = set(loading.get("unexpected_keys", []))
    if missing:
        raise RuntimeError(
            f"Native checkpoint has {len(missing)} missing keys; refusing random init: {missing[:12]}"
        )
    allowed = re.compile(r"(^|\.)mtp\.|^vision\.|^aligner\.|^image_(start|end|newline)$")
    invalid = sorted(key for key in unexpected if not allowed.search(key))
    if invalid:
        raise RuntimeError(f"Native checkpoint has unmapped keys: {invalid[:12]}")
    if torch.cuda.is_available():
        from accelerate import dispatch_model

        devices = native_device_map(config.text_config.num_hidden_layers, torch.cuda.device_count())
        dispatch_model(model, device_map=devices, main_device=0)
    model.config.use_cache = False
    return model, tokenizer


def prepare_native_model(model, mode, rank=16):
    """Select real trainable weights and install streamed routed computation."""
    from native_training import inject_lora, set_trainable_mode

    if mode == "lora":
        adapters = inject_lora(model, _LORA_TARGETS, rank=rank, alpha=2 * rank)
        set_trainable_mode(model, "lora")
        return model, adapters, None

    # Dense FP8 projections must be materialized individually for Adam. Routed
    # FP8Experts and all Engram tensors stay packed/frozen in their native form.
    modules = dict(model.named_modules())
    for name, module in list(modules.items()):
        if "engram" in name.lower() or ".experts." in name.lower():
            continue
        if module.__class__.__name__ not in {"FP8Linear", "FP8GroupedLinear"}:
            continue
        weight = _dequant_dense(module).bfloat16()
        replacement = _projection(weight, getattr(module, "bias", None), trainable=True)
        parent_name, _, child = name.rpartition(".")
        parent = modules[parent_name] if parent_name else model
        setattr(parent, child, replacement)

    set_trainable_mode(model, "dense" if mode == "dense" else "full")
    if mode == "dense":
        return model, {}, None

    stream = install_streamed_experts(model)
    return model, {}, stream


def install_streamed_experts(model):
    """Bind custom autograd to HF's actual packed FP4 expert tensors."""
    import numpy as np
    from streamed_experts import BucketStore, ExpertStream

    root = Path(os.environ.get("DEEPSEEK_STREAM_ROOT", "/work/streamed"))
    host = Path(os.environ.get("DEEPSEEK_MASTER_DIR", "/run/deepseek-master"))
    store = BucketStore(root / "nvme", host)
    stream = ExpertStream(store)
    route_dir = root / "nvme" / "routes"
    route_dir.mkdir(parents=True, exist_ok=True)
    publishers = {}

    for layer_index, layer in enumerate(model.model.layers):
        block = layer.mlp
        experts = block.experts
        # Custom backward owns expert gradients; ordinary Adam must not allocate
        # optimizer states for the full native routed checkpoint.
        for parameter in experts.parameters():
            parameter.requires_grad_(False)
        block.gate.weight.requires_grad_(False)
        key_prefix = f"layer{layer_index}"
        gate_up = experts.gate_up_proj
        down = experts.down_proj
        intermediate = gate_up.shape[1] // 2

        def parts_for(key, experts=experts, gate_up=gate_up, down=down,
                      intermediate=intermediate):
            expert = int(key.rsplit("e", 1)[-1])
            raw = {
                "w1": gate_up[expert, :intermediate],
                "w3": gate_up[expert, intermediate:],
                "w2": down[expert],
            }
            gate_scale = experts.gate_up_proj_scale_inv[expert]
            scales = {
                "w1": gate_scale[:intermediate],
                "w3": gate_scale[intermediate:],
                "w2": experts.down_proj_scale_inv[expert],
            }
            return raw, scales

        def native_for(key):
            raw, scales = parts_for(key)
            return {
                name: dequant_fp4(value, scales[name],
                                  (value.shape[0], value.shape[1] * 2)).bfloat16()
                for name, value in raw.items()
            }

        # Save the exact top-k choices with every example and layer. Backward uses
        # these same tensors in its custom Function, so replay cannot change buckets.
        def forward(hidden, image_mask=None, block=block, native_for=native_for,
                    key_prefix=key_prefix, layer_index=layer_index):
            flat = hidden.reshape(-1, hidden.shape[-1])
            _, weights, indices = block.gate(hidden, image_mask)
            row = getattr(stream, "current_row", 0)
            route_path = route_dir / f"{row:06d}-layer{layer_index:02d}.npz"
            temporary = route_path.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                np.savez(handle, indices=indices.detach().cpu().numpy(),
                         weights=weights.detach().cpu().numpy())
            temporary.rename(route_path)

            output = torch.zeros_like(flat, dtype=torch.float32)
            for expert in torch.unique(indices).tolist():
                token, slot = torch.where(indices == expert)
                key = f"{key_prefix}e{expert}"
                x = flat[token]
                route = weights[token, slot, None]
                value = ExpertComputation.apply(x, route, key, stream, native_for)
                output.index_add_(0, token, value.float())
            output = output + block.shared_experts(flat).float()
            return output.to(hidden.dtype).view_as(hidden)

        block.forward = forward

        # Persist FP32 masters in host tmpfs one native tensor at a time. The only
        # full checkpoint is the original packed FP4/FP8 model, never BF16 experts.
        for expert in range(gate_up.shape[0]):
            raw, scales = parts_for(f"{key_prefix}e{expert}")
            for suffix, value in raw.items():
                shape = (value.shape[0], value.shape[1] * 2)
                master = dequant_fp4(value, scales[suffix], shape).float().cpu().numpy()
                stream.record(f"{key_prefix}e{expert}.{suffix}", master)

        def publish(key, master, packed, experts=experts, gate_up=gate_up, down=down,
                    intermediate=intermediate):
            head, suffix = key.rsplit(".", 1)
            expert = int(head.rsplit("e", 1)[-1])
            target = down[expert] if suffix == "w2" else gate_up[expert,
                0 if suffix == "w1" else intermediate:]
            if suffix == "w1":
                target = gate_up[expert, :intermediate]
            values, scales = packed
            with torch.no_grad():
                target.copy_(torch.as_tensor(values, dtype=target.dtype, device=target.device))
                gate_scale = experts.gate_up_proj_scale_inv
                if suffix == "w2":
                    scale_target = experts.down_proj_scale_inv[expert]
                else:
                    rows = slice(0, intermediate) if suffix == "w1" else slice(intermediate, None)
                    scale_target = gate_scale[expert, rows]
                if scale_target.dtype == torch.uint8:
                    encoded = torch.as_tensor(scales, dtype=torch.uint8,
                                               device=scale_target.device)
                else:
                    encoded = torch.exp2(torch.as_tensor(scales, device=scale_target.device).float()
                                         - 127).to(scale_target.dtype)
                scale_target.copy_(encoded)

        publishers[key_prefix] = publish

    def publish_native(key, master, packed):
        layer = key.rsplit(".", 1)[0].rsplit("e", 1)[0]
        publishers[layer](key, master, packed)

    stream.publish_native = publish_native
    return stream


def save_native_candidate(model, adapters, output, rank=16):
    """Save a reloadable mixed-native candidate and a small optimizer artifact."""
    from safetensors.torch import save_file

    output = Path(output)
    merged = output / "merged"
    merged.mkdir(parents=True, exist_ok=True)
    if adapters:
        modules = dict(model.named_modules())
        for name, adapter in list(adapters.items()):
            parent_name, _, child = name.rpartition(".")
            parent = modules[parent_name] if parent_name else model
            setattr(parent, child, merge_lora(adapter))
        state = {
            f"{name}.{suffix}": parameter.detach().cpu()
            for name, adapter in adapters.items()
            for suffix, parameter in (("A", adapter.A), ("B", adapter.B))
        }
        (output / "adapter_config.json").write_text(json.dumps({
            "mode": "lora", "rank": rank, "alpha": 2 * rank, "targets": _LORA_TARGETS,
        }, indent=2) + "\n")
    else:
        state = {
            name: parameter.detach().cpu()
            for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        (output / "adapter_config.json").write_text('{"mode": "dense_or_streamed"}\n')
    save_file(state, output / "adapter.safetensors")
    model.save_pretrained(merged, safe_serialization=True)


def fit(base, work, output, mode=None):
    """Run answer-only SFT with one native model process per training node."""
    import datetime
    import torch.distributed as dist

    work = Path(work)
    output = Path(output)
    params = json.loads((work / "params.json").read_text())
    mode = mode or params.get("mode", "lora")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    if mode == "streamed" and world != 1:
        raise ValueError("Streamed full-expert SFT runs on one node so its host master is bounded")

    try:
        model, tokenizer = load_native_model(base, mode)
        model, adapters, stream = prepare_native_model(model, mode, params.get("adapter_rank", 16))
        rows = []
        with (work / "data.jsonl").open() as handle:
            for line in handle:
                if line.strip():
                    messages = json.loads(line)["messages"]
                    ids, labels = supervised_example(tokenizer, messages, params["max_tokens"])
                    rows.append((torch.tensor(ids), torch.tensor(labels)))
        if not rows:
            raise ValueError("No supervised examples")
        local = rows[rank::world]
        if not local:
            raise ValueError("Every training node needs at least one supervised row")

        device = model.model.embed_tokens.weight.device
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=params["learning_rate"], weight_decay=0)
        max_steps = len(local)
        if world > 1:
            counts = torch.tensor([len(local)], device=device)
            dist.all_reduce(counts, op=dist.ReduceOp.MAX)
            max_steps = int(counts.item())
        history = []
        save = world == 1 or os.environ.get("NODE_RANK") == "1"

        for epoch in range(params["epochs"]):
            total_loss = torch.zeros((), dtype=torch.float64, device=device)
            total_tokens = torch.zeros((), dtype=torch.float64, device=device)
            for index in range(max_steps):
                has_row = index < len(local)
                if has_row:
                    ids, labels = local[index]
                    ids = ids.unsqueeze(0).to(device)
                    labels = labels.unsqueeze(0).to(device)
                    if stream is not None:
                        stream.current_row = rank + index * world
                    result = model(input_ids=ids, use_cache=False)
                    logits = result.logits if hasattr(result, "logits") else result[0]
                    targets = labels[:, 1:]
                    count = int((targets != -100).sum().item())
                    loss = F.cross_entropy(
                        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                        targets.reshape(-1), ignore_index=-100, reduction="sum",
                    )
                else:
                    count = 0
                    loss = torch.zeros((), device=device)

                global_count = torch.tensor([count], dtype=torch.float64, device=device)
                if world > 1:
                    dist.all_reduce(global_count)
                if float(global_count.item()) == 0:
                    raise ValueError("No answer tokens in this global step")
                if has_row:
                    (loss / global_count).backward()

                # Each local loss was already divided by the global token count;
                # SUM therefore produces the exact global mean, including odd rows.
                for parameter in trainable:
                    if parameter.grad is None:
                        parameter.grad = torch.zeros_like(parameter)
                    if world > 1:
                        dist.all_reduce(parameter.grad)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if stream is not None:
                    stream.step(publish=stream.publish_native,
                                lr=params.get("expert_learning_rate", params["learning_rate"]))

                reduced = torch.stack((loss.detach().double(), torch.tensor(float(count), device=device)))
                if world > 1:
                    dist.all_reduce(reduced)
                total_loss += reduced[0]
                total_tokens += reduced[1]

            if total_tokens.item() == 0:
                raise ValueError("No supervised answer tokens")
            metric = {"epoch": epoch + 1, "tokens": int(total_tokens.item()),
                      "loss": float(total_loss.item() / total_tokens.item())}
            history.append(metric)
            if rank == 0:
                print(json.dumps({"mode": mode, **metric}), flush=True)
            if save:
                (output / "metrics.json").write_text(json.dumps(history, indent=2) + "\n")

        if save:
            if stream is not None:
                # Training is complete: free NVMe moments before writing the native
                # candidate. The base plus candidate need only ~1TB, not 3.2TB.
                for key in stream.store.keys():
                    bucket = stream.store.open(key)
                    moments = bucket.moments_path
                    stream.store.close(key)
                    moments.unlink()
            save_native_candidate(model, adapters, output, params.get("adapter_rank", 16))
        if world > 1:
            dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("lora", "dense", "streamed"))
    parser.add_argument("--base", default=os.environ.get("BASE_MODEL"))
    parser.add_argument("--work", default="/work")
    parser.add_argument("--output", default="/output")
    arguments = parser.parse_args()
    if not arguments.base:
        parser.error("--base or BASE_MODEL is required")
    fit(arguments.base, arguments.work, arguments.output, arguments.mode)
