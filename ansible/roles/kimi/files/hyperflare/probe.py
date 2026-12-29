"""Check the mapped loader, compressed scale reuse and SiTU arithmetic on CUDA."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

HIDDEN, WIDTH, TOP_K = 3584, 384, 16
PREFIXES = tuple(f"language_model.model.layers.1.block_sparse_moe.experts.{i}" for i in range(32))


def fixture():
    # Two distinct partitions have the same local dimensions as Kimi at TP8.
    tensors = {}
    for prefix in PREFIXES:
        for name in ("w1", "w3", "w2"):
            rows, cols = (HIDDEN, 2 * WIDTH) if name == "w2" else (2 * WIDTH, HIDDEN)
            key = f"{prefix}.{name}"
            tensors[key + ".weight_packed"] = torch.randint(256, (rows, cols // 2), dtype=torch.uint8)
            scales = torch.randint(119, 121, (rows, cols // 32), dtype=torch.uint8)
            scales.view(-1)[::97] = 121  # Exercise CSF exception records.
            tensors[key + ".weight_scale"] = scales
    return tensors


def reference(tensors, start, x, ids, weights):
    """Decode E2M1 nibbles and E8M0 blocks independently of b12x."""
    positive = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=x.device)
    lut = torch.cat((positive, -positive))
    scores = x.new_zeros((len(x), len(PREFIXES)), dtype=torch.float32)
    scores.scatter_(1, ids.long(), weights)
    total = torch.zeros_like(x, dtype=torch.float32)

    def decode(key, down=False):
        packed = tensors[key + ".weight_packed"]
        exponents = tensors[key + ".weight_scale"]
        end = start + WIDTH
        if down:
            packed = packed[:, start // 2:end // 2]
            exponents = exponents[:, start // 32:end // 32]
        else:
            packed = packed[start:end]
            exponents = exponents[start:end]
        packed = packed.to(x.device)
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
        scales = torch.exp2(exponents.to(x.device).float() - 127)
        return lut[codes.long()] * scales.repeat_interleave(32, dim=1)

    for i, prefix in enumerate(PREFIXES):
        gate = x.float() @ decode(prefix + ".w1").T
        up = x.float() @ decode(prefix + ".w3").T
        hidden = 4 * (gate / 4).tanh() * gate.sigmoid() * (25 * (up / 25).tanh())
        total += scores[:, i:i + 1] * (hidden @ decode(prefix + ".w2", down=True).T)
    return total


def main():
    from experts import RoutedExperts
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from mapped import MappedWeights

    class ProbeLoader(MappedWeights, DirectWeightLoader):
        pass

    torch.manual_seed(1709)
    device = torch.device("cuda", 0)
    run = RoutedExperts(device)
    sample = fixture()
    scratch = tuple(torch.empty((len(PREFIXES), *shape), dtype=torch.uint8, device=device)
                    for shape in ((2 * WIDTH, HIDDEN // 32), (HIDDEN, 16)))
    with TemporaryDirectory(dir=Path.home()) as folder:
        save_file(sample, Path(folder) / "model.safetensors")
        with ProbeLoader(inspect_indexed_checkpoint(folder), device) as loader:
            layers = [loader.load_fp4_experts(
                PREFIXES, hidden_size=HIDDEN, intermediate_size=2 * WIDTH,
                intermediate_range=(start, start + WIDTH), format="mxfp4", activation_mode="a16",
                projection_names=("w1", "w3", "w2"), weight_name="weight_packed",
                activation="situ", w13_layout="w31", scale_compression="csf", scale_scratch=scratch,
            ) for start in (0, WIDTH)]

    x = torch.randn((64, HIDDEN), device=device, dtype=torch.bfloat16)
    logits, ids = torch.randn((64, len(PREFIXES)), device=device).topk(TOP_K)
    ids, weights = ids.int(), logits.softmax(dim=1)
    expected = [reference(sample, start, x, ids, weights) for start in (0, WIDTH)]
    for rows in (1, 64):
        for i, layer in enumerate(layers):
            actual = run(layer, x[:rows], ids[:rows], weights[:rows])
            target = expected[i][:rows]
            error = ((actual.float() - target).norm() / target.norm()).item()
            if actual.shape != target.shape or actual.dtype != x.dtype or not error < 0.03:
                raise RuntimeError(f"Kimi expert probe failed on partition {i}, rows={rows}, relative L2={error}")
            print(f"Hyperflare W4A16 partition {i}, rows={rows}, relative L2={error:.5f}")


if __name__ == "__main__":
    main()
