"""Synchronous, token-weighted output-head LoRA on both nodes."""
import datetime
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def save_merged(model, output, head_file, a, b):
    # Replace only the shard containing the head. All other files reference
    # the verified, read-only base at its absolute path on blackwells1.
    staging = output / "merged.partial"
    staging.mkdir()
    for item in model.iterdir():
        if not item.name.startswith(".") and item.name != head_file:
            (staging / item.name).symlink_to(item)
    with safe_open(model / head_file, framework="pt", device="cpu") as source:
        weights = {name: source.get_tensor(name) for name in source.keys()}
        metadata = source.metadata()
    head = weights["head.weight"]
    new_head = torch.addmm(head.float(), b, a).to(head.dtype)
    if not torch.isfinite(new_head).all() or torch.equal(new_head, head):
        raise ValueError("SFT produced a nonfinite or unchanged merged head")
    weights["head.weight"] = new_head
    save_file(weights, staging / head_file, metadata=metadata)
    if not torch.equal(load_file(staging / head_file)["head.weight"], new_head):
        raise ValueError("Saved head failed reload validation")
    save_file({"A": a, "B": b}, output / "adapter.safetensors")
    staging.rename(output / "merged")


def update(head, a, b, optimizer, x, y):
    """Sum over target tokens. A rank with no local tokens still contributes."""
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        frozen = F.linear(x, head).float()
    logits = frozen + F.linear(F.linear(x.float(), a), b)
    loss = F.cross_entropy(logits, y, reduction="sum")
    loss.backward()
    stats = torch.stack((loss.detach().double(), loss.new_tensor(len(y)).double()))
    dist.all_reduce(stats)
    if not torch.isfinite(stats).all() or stats[1] == 0:
        raise ValueError("Invalid global loss or token count")
    for param in (a, b):
        dist.all_reduce(param.grad)
        param.grad.div_(stats[1])
    torch.nn.utils.clip_grad_norm_([a, b], 1.0, error_if_nonfinite=True)
    optimizer.step()
    return stats


def fit(model, work, output, device, local_rank, per_node):
    params = json.loads((work / "params.json").read_text())
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    head_file = index["head.weight"]
    head = load_file(model / head_file)["head.weight"].to(device)
    vocab, dim = head.shape
    rank = params["adapter_rank"]
    torch.manual_seed(1214)
    a = torch.nn.Parameter(torch.randn(rank, dim, device=device) / math.sqrt(dim))
    b = torch.nn.Parameter(torch.zeros(vocab, rank, device=device))
    dist.broadcast(a.data, 0)
    optimizer = torch.optim.AdamW([a, b], lr=params["learning_rate"], weight_decay=0)
    local_rows = len(list(work.glob("*.safetensors")))
    steps = torch.tensor(local_rows, device=device)
    dist.all_reduce(steps, op=dist.ReduceOp.MAX)
    if local_rows == 0 or steps.item() - local_rows > 1:
        raise ValueError("Missing local supervised examples")

    history = []
    for epoch in range(params["epochs"]):
        total = torch.zeros(2, dtype=torch.float64, device=device)
        for i in range(steps.item()):
            if i < local_rows:
                row = load_file(work / f"{i}.safetensors")
                x = row["x"][local_rank::per_node].to(device)
                y = row["y"][local_rank::per_node].to(device)
            else:
                x = head.new_empty((0, dim))
                y = torch.empty(0, device=device, dtype=torch.long)
            total += update(head, a, b, optimizer, x, y)
        history.append({"epoch": epoch + 1, "tokens": int(total[1]), "loss": float(total[0] / total[1])})
        if dist.get_rank() == 0:
            print(json.dumps(history[-1]), flush=True)

    if dist.get_rank() == per_node:  # first rank on the inference server
        save_merged(model, output, head_file, a.detach().cpu(), b.detach().cpu())
    dist.barrier()
    if local_rank == 0:
        (output / "metrics.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=10))
    try:
        if dist.get_world_size() != 16 or torch.cuda.device_count() != 8:
            raise RuntimeError("Expected both 8-GPU hosts in one 16-rank job")
        fit(Path(os.environ["BASE_MODEL"]), Path("/work"), Path("/output"), torch.device("cuda", local), local, 8)
    finally:
        dist.destroy_process_group()
