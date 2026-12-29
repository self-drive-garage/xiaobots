"""What both models need: a checkpoint on disk, adapters, and forward steps that keep memory bounded."""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint

NARROW, WIDE = torch.bfloat16, torch.float32  # For weights and activations, and for the steps that need more precision.
INDEX = "model.safetensors.index.json"
PART = 1024  # Tokens handled together in the steps that need the most memory. It changes no result.
SCALE = 2.0  # The strength of an adapter, which other tools call alpha / rank.


class Files:
    """The tensors of a checkpoint, read lazily."""

    def __init__(self, path):
        self.path = Path(path)
        self.where = json.loads((self.path / INDEX).read_text())["weight_map"]
        self.open = {name: safe_open(self.path / name, "pt") for name in set(self.where.values())}

    def require(self, needed, ignored):
        """Refuse a checkpoint with missing or unknown tensors."""
        present = {name for name in self.where if not ignored(name)}
        if needed != present:
            missing, unknown = sorted(needed - present), sorted(present - needed)
            raise ValueError(f"The checkpoint lacks {missing[:5]} and has unknown tensors {unknown[:5]}")

    def raw(self, name):
        return self.open[self.where[name]].get_tensor(name)

    def unrounded(self, name, shape):
        weight = self.raw(name)
        if weight.shape != shape or weight.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"{name} is not the expected unrounded tensor")
        return weight


def spread(count, devices):
    """Give each layer a device, in order and evenly."""
    return [torch.device(devices[n * len(devices) // count]) for n in range(count)]


def move(x, device):
    """Bring a tensor to another device by way of the host.

    These nodes translate addresses (IOMMU). NVIDIA does not support direct copies between GPUs in that
    setup, because they can damage data without an error. Gradients take the same way back.
    """
    return x if x.device == device else x.to("cpu").to(device)


def new_adapter(rank, inputs, outputs, random, device, groups=()):
    """Two factors whose product is added to a weight. It starts at zero, so an untrained adapter changes nothing."""
    a = (torch.rand(*groups, rank, inputs, generator=random) * 2 - 1) / math.sqrt(inputs)
    b = torch.zeros(*groups, outputs, rank)
    return [t.to(device, WIDE).requires_grad_() for t in (a, b)]


def linear(x, weight):
    return F.linear(x, weight.to(x.dtype))


def forget(function, *inputs):
    """Run a function and keep only its inputs. The backward pass calculates the steps in between once more."""
    return checkpoint(function, *inputs, use_reentrant=False, preserve_rng_state=False)


def in_parts(function, *tensors):
    return torch.cat([forget(function, *part) for part in zip(*(t.split(PART, 1) for t in tensors))], 1)


def by_expert(chosen, experts):
    """Sort the choices by expert. Return their order, the token of each, and how many each expert gets."""
    flat = chosen.flatten()
    order = flat.argsort(stable=True)
    return order, order // chosen.shape[1], flat.bincount(minlength=experts).tolist()


def token_losses(x, head, targets):
    """The negative log-probability of each target."""
    part = lambda x, targets: F.cross_entropy(F.linear(x.to(WIDE), head), targets, reduction="none")
    return torch.cat([forget(part, *p) for p in zip(x.split(PART), targets.split(PART))])
