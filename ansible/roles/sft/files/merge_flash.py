#!/usr/bin/env python3
"""Merge the pinned NeMo Flash LoRA into a fresh native Mistral checkpoint on CPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile


# Hash of the canonical model manifest, as recorded by download_model.py.
MANIFEST = "cd6ea11f88cd45c6df6e7a243581639dced8b698d52c081a80725e0346d1f7e4"
INDEX = "consolidated.safetensors.index.json"
SHARDS = {f"consolidated-{i:05d}-of-00013.safetensors" for i in range(1, 14)}
ASSETS = SHARDS | {INDEX, "params.json", "tekken.json", "LICENSE.md", "README.md"}
RECEIPT = ".flash-merged.json"
ADAPTER = "adapter_model.safetensors"
PREFIX = "base_model.model."
RANK = 256
ALPHA = 512

# Inverse of NeMo AutoModel 5dafb6a, components/models/nemochonk/state_dict_adapter.py.
# GDP packs the six projections in this order. Only V, K and beta carry Householder steps.
GDP = (("wo_gate", 2560), ("wv", 7680), ("wk", 15360), ("wq", 5120), ("w_beta", 120), ("w_decay", 40))
ATTENTION = {f"self_attn.{key}_proj": f"attention.w{key}" for key in "qkvo"}
MOE = {
    "moe.fc1_latent_proj": "routed_expert_down_proj",
    "moe.fc2_latent_proj": "routed_expert_up_proj",
    "moe.shared_experts.up_proj": "shared_experts.w1",
    "moe.shared_experts.down_proj": "shared_experts.w2",
}


def projections(pattern):
    """Map each native adapter pair to the released projection(s) it updates."""
    # NeMo groups ME and *E into one layer. A dense '-' gets its own layer.
    for layer, index in enumerate(i for i, symbol in enumerate(pattern) if symbol != "E"):
        source = f"model.language_model.layers.{layer}."
        target = f"layers.{index}."
        if pattern[index] == "M":
            yield source + "mixer.in_proj", [target + "attention." + key for key, _ in GDP]
            direct = {"mixer.out_proj": "attention.wo"}
        elif pattern[index] == "*":
            direct = ATTENTION
        elif pattern[index] == "-":
            direct = {"mlp.up_proj": "ffn.ffn.w1", "mlp.down_proj": "ffn.ffn.w2"}
        else:
            raise ValueError("Unknown Flash layer")
        if pattern[index + 1:index + 2] == "E":
            direct = {**direct, **MOE}
        for name, key in direct.items():
            yield source + name, [target + key]
    yield "mtp.layers.0.eh_proj", ["mtp_linear"]
    for name, key in {**ATTENTION, **MOE}.items():
        yield "mtp.layers.0." + name, ["mtp_layers.0." + key]


def split_gdp(b):
    for (name, _), block in zip(GDP, b.split([width for _, width in GDP])):
        if name in ("wv", "wk", "w_beta"):
            # Training is step-major. The released rows are head-major.
            block = block.unflatten(0, (3, 40, -1)).transpose(0, 1).flatten(0, 2)
        yield block


def adapter_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def plan_updates(tensors, pattern, shard_for):
    """Validate names and ranks from the header before copying any base shard."""
    plan = {f"{PREFIX}{name}": [target + ".weight" for target in targets]
            for name, targets in projections(pattern)}
    expected = {f"{name}.lora_{side}.weight" for name in plan for side in "AB"}
    if len(plan) != 289 or set(tensors.keys()) != expected:
        raise ValueError("Unexpected LoRA tensor set for Flash")
    targets = {key for group in plan.values() for key in group}
    if len(targets) != 489 or set(shard_for.values()) != SHARDS or not targets <= shard_for.keys():
        raise ValueError("Flash index does not cover every target projection")
    for name in plan:
        a, b = [tensors.get_slice(f"{name}.lora_{side}.weight").get_shape() for side in "AB"]
        if len(a) != 2 or len(b) != 2 or a[0] != RANK or b[1] != RANK:
            raise ValueError(f"Wrong rank or shape for {name}")
    return plan


def updates(tensors, plan, shard_for, shard):
    """Read one pair at a time. Fused GDP projections can span multiple shards."""
    import torch

    for name, targets in plan.items():
        if not any(shard_for[key] == shard for key in targets):
            continue
        a, b = [tensors.get_tensor(f"{name}.lora_{side}.weight") for side in "AB"]
        if not all(t.is_floating_point() and torch.isfinite(t).all() for t in (a, b)):
            raise ValueError(f"Invalid LoRA values for {name}")
        blocks = split_gdp(b) if len(targets) > 1 else [b]
        for target, block in zip(targets, blocks, strict=True):
            if shard_for[target] == shard:
                yield target, (a.float(), block.float())


def patch_shard(path, changes):
    """Update only selected BF16 byte ranges. Preserve the original header and all MXFP4 bytes."""
    import torch

    changed = 0
    with path.open("r+b") as stream:
        length, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(length))
        for name, (a, b) in changes:
            entry = header[name]
            start, end = entry["data_offsets"]
            rows, cols = b.size(0), a.size(1)
            if (entry["dtype"] != "BF16" or entry["shape"] != [rows, cols]
                    or end - start != 2 * rows * cols or not 0 <= start < end <= path.stat().st_size - 8 - length):
                raise ValueError(f"Unexpected base tensor for {name}")
            stream.seek(8 + length + start)
            # Bound working memory even for the wide dense MLPs.
            for block in b.split(1024):
                size = block.size(0) * cols * 2
                offset = stream.tell()
                raw = bytearray(stream.read(size))
                weight = torch.frombuffer(raw, dtype=torch.bfloat16).view(-1, cols)
                merged = torch.addmm(weight.float(), block, a, alpha=ALPHA / RANK).bfloat16()
                if not torch.isfinite(merged).all():
                    raise ValueError(f"Nonfinite merged projection for {name}")
                changed += (merged != weight).sum().item()
                weight.copy_(merged)
                stream.seek(offset)
                stream.write(raw)
                stream.seek(offset)
                if stream.read(size) != raw:
                    raise OSError(f"Failed to verify merged projection for {name}")
        stream.flush()
        os.fsync(stream.fileno())
    return changed


def fingerprints(folder):
    files = {}
    for name in ASSETS:
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or unsafe model asset: {name}")
        info = path.stat()
        files[name] = [info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns]
    return files


def check(output, checkpoint=None, run=None):
    """Boot-time verification uses only the standard library and the local file fingerprints."""
    receipt = output / RECEIPT
    if (output.is_symlink() or receipt.is_symlink()
            or {entry.name for entry in output.iterdir()} != ASSETS | {RECEIPT}):
        raise ValueError("Unexpected merged model layout")
    state = json.loads(receipt.read_text())
    if (state.get("rank") != RANK or state.get("alpha") != ALPHA
            or state["manifest_sha256"] != MANIFEST or state["verified"] != fingerprints(output)
            or state["changed_elements"] <= 0 or (run is not None and state["run"] != run)):
        raise ValueError("Merged Flash receipt does not match this model or run")
    if checkpoint and adapter_digest(checkpoint / ADAPTER) != state["adapter_sha256"]:
        raise ValueError("Different adapter from the one used to build this model")
    return state


def merge(base, checkpoint, output, run=None):
    import torch
    from safetensors import safe_open

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if any(output.resolve().is_relative_to(p.resolve()) for p in (base, checkpoint)):
        raise ValueError("Output must be separate from both inputs")
    if any(path.is_symlink() for path in (base, base / ".mistral-complete.json", checkpoint,
                                         checkpoint / "adapter_config.json", checkpoint / ADAPTER)):
        raise ValueError("Unexpected symlink in Flash inputs")
    receipt = json.loads((base / ".mistral-complete.json").read_text())
    if receipt["manifest_sha256"] != MANIFEST or receipt["verified"] != fingerprints(base):
        raise ValueError("Base does not match the pinned Flash snapshot")
    if shutil.disk_usage(output.parent).free < sum(v[1] for v in receipt["verified"].values()):
        raise ValueError("Insufficient free space for a separate Flash checkpoint")
    config = json.loads((checkpoint / "adapter_config.json").read_text())
    if (config["peft_type"] != "LORA" or config["r"] != RANK or config["lora_alpha"] != ALPHA
            or config.get("use_dora") or config.get("use_rslora") or config.get("modules_to_save")
            or config.get("rank_pattern") or config.get("alpha_pattern") or config.get("bias") != "none"):
        raise ValueError(f"Expected the pinned rank-{RANK}, alpha-{ALPHA} Flash LoRA")
    digest = adapter_digest(checkpoint / ADAPTER)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    pattern = json.loads((base / "params.json").read_text())["hybrid_layer_pattern"]
    shard_for = json.loads((base / INDEX).read_text())["weight_map"]
    with (safe_open(checkpoint / ADAPTER, framework="pt", device="cpu", backend="pread") as tensors,
          tempfile.TemporaryDirectory(dir=output.parent, prefix=".merge-") as tmp):
        plan = plan_updates(tensors, pattern, shard_for)
        stage = Path(tmp)
        changed = 0
        for name in sorted(ASSETS):
            dest = stage / name
            shutil.copyfile(base / name, dest)
            if name in SHARDS:
                changed += patch_shard(dest, updates(tensors, plan, shard_for, name))
                print(f"Verified {name}", flush=True)
        if not changed or fingerprints(base) != receipt["verified"]:
            raise ValueError("No effective LoRA updates or the base changed during export")
        state = dict(manifest_sha256=MANIFEST, adapter_sha256=digest, run=run, rank=RANK, alpha=ALPHA,
                     changed_elements=changed, verified=fingerprints(stage))
        (stage / RECEIPT).write_text(json.dumps(state, sort_keys=True))
        check(stage, checkpoint, run)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    return state


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        state = check(args.output, args.checkpoint, args.run)
    else:
        if not args.base or not args.checkpoint:
            parser.error("--base and --checkpoint are required to merge")
        state = merge(args.base, args.checkpoint, args.output, args.run)
    print(json.dumps({key: value for key, value in state.items() if key != "verified"}))


if __name__ == "__main__":
    main()
