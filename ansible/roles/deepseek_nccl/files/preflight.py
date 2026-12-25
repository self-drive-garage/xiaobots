"""Check every rank with NCCL, including the path between the two servers."""
import json
import os
import socket
from datetime import timedelta

import torch
from torch import distributed as dist


def check():
    rank, world, local = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    if world not in (8, 16) or torch.cuda.device_count() != 8:
        raise RuntimeError("Expected eight visible GPUs per node and one or two nodes")
    if os.environ.get("NCCL_P2P_DISABLE") != "1" or os.environ.get("NCCL_SHM_DISABLE") != "0":
        raise RuntimeError("Unsafe transport settings for translated IOMMU")
    torch.cuda.set_device(local)
    props = torch.cuda.get_device_properties(local)
    if props.major != 12 or props.total_memory < 92 * 2**30:
        raise RuntimeError(f"Unexpected GPU {local}: {props}")
    dist.init_process_group("nccl", timeout=timedelta(seconds=100),
                            device_id=torch.device("cuda", local))
    try:
        for size in (1, 4 * 1024 * 1024):
            tensor = torch.full((size,), rank + 1, device="cuda", dtype=torch.float32)
            dist.all_reduce(tensor)
            if not torch.all(tensor == world * (world + 1) // 2).item():
                raise RuntimeError(f"Incorrect reduction at rank {rank}")
        # Exercise the gather used for model-parallel projections.
        own = torch.tensor([rank], dtype=torch.int64, device="cuda")
        ranks = torch.empty(world, device="cuda", dtype=torch.int64)
        dist.all_gather_into_tensor(ranks, own)
        if ranks.tolist() != list(range(world)):
            raise RuntimeError("Duplicate or missing ranks")
        dist.barrier()
        if local == 0:
            print(json.dumps(dict(host=socket.gethostname(), world_size=world,
                                  nccl=torch.cuda.nccl.version(), checksum=tensor[0].item(),
                                  status="passed")), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    check()
