"""Optional eight-GPU test inside the built image, using only Kimi's config.json.

Mount this file and the pinned config.json under /test. Start eight workers
with torchrun and provide a shared, writable HOME for the temporary fixture.
"""

import json
import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from experts import RoutedExperts
from hyperflare_kimi import HyperflareMoE
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.kimi3 import pointwise
from hyperflare_recipes.recipes.kimi3.weights import KimiWeightLoader
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from mapped import MappedWeights
from safetensors.torch import save_file


class Loader(MappedWeights, KimiWeightLoader):
    def load_attention(self, index):
        return None


def data(folder):
    c = json.loads(Path("/test/config.json").read_text())
    # Keep full projection widths and TP8 partitions, with fewer expert rows.
    c["text_config"]["num_experts"] = 64
    (folder / "config.json").write_text(json.dumps(c))
    prefix = "language_model.model.layers.1."
    t = {
        prefix + n + ".weight": torch.ones(7168, dtype=torch.bfloat16)
        for n in [
            "input_layernorm",
            "post_attention_layernorm",
            "self_attention_res_norm",
            "self_attention_res_proj",
            "mlp_res_norm",
            "mlp_res_proj",
        ]
    }
    p = prefix + "block_sparse_moe."
    t[p + "routed_expert_norm.weight"] = torch.ones(3584, dtype=torch.bfloat16)
    t[p + "gate.e_score_correction_bias"] = torch.zeros(64)
    for name, shape in [
        ("gate", (64, 7168)),
        ("routed_expert_down_proj", (3584, 7168)),
        ("routed_expert_up_proj", (7168, 3584)),
        ("shared_experts.up_proj", (6144, 7168)),
        ("shared_experts.gate_proj", (6144, 7168)),
        ("shared_experts.down_proj", (7168, 6144)),
    ]:
        t[p + name + ".weight"] = torch.randn(shape, dtype=torch.bfloat16) * 0.012
    for i in range(64):
        for name in ["w1", "w3", "w2"]:
            n, m = (3584, 3072) if name == "w2" else (3072, 3584)
            k = p + "experts." + str(i) + "." + name
            t[k + ".weight_packed"] = torch.randint(256, (n, m // 2), dtype=torch.uint8)
            t[k + ".weight_scale"] = torch.randint(119, 121, (n, m // 32), dtype=torch.uint8)
    save_file(t, folder / "model.safetensors")


class Group:
    def all_gather(self, t, dim):
        out = [torch.empty_like(t) for _ in range(8)]
        dist.all_gather(out, t)
        return torch.cat(out, dim=dim)

    def all_reduce(self, t):
        dist.all_reduce(t)
        return t


def main():
    rank = int(os.environ["LOCAL_RANK"])
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev)
    torch.manual_seed(567)
    if rank == 0:
        temp = tempfile.TemporaryDirectory(dir=Path.home())
        data(Path(temp.name))
    path = [temp.name if rank == 0 else None]
    dist.broadcast_object_list(path)
    with Loader(
        inspect_indexed_checkpoint(path[0]),
        dev,
        shard=TensorParallelShard(rank, 8),
        expert_scale_compression="csf",
    ) as loader:
        w = loader.load_layer(1)
    layer = HyperflareMoE(1)
    layer.bind(
        w,
        RoutedExperts(dev),
        Group(),
        pointwise,
        torch.tensor([rank * 448], dtype=torch.int32, device=dev),
        loader.config.text,
    )
    with torch.inference_mode():
        for size in [1, 64, 7, 1]:
            torch.manual_seed(777)
            x = torch.randn((size, 7168), dtype=torch.bfloat16, device=dev)
            y = layer(x)
            assert y.shape == x.shape and torch.isfinite(y).all() and y.float().std() > 0.1
            ref = y.clone()
            dist.broadcast(ref, 0)
            torch.testing.assert_close(y, ref, atol=0, rtol=0)
            if rank == 0:
                print(
                    "TP8 complete MoE rank agreement",
                    size,
                    "std",
                    y.float().std().item(),
                    "peak",
                    torch.cuda.max_memory_allocated() / 2**30,
                    flush=True,
                )
    dist.barrier()
    if rank == 0:
        temp.cleanup()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
