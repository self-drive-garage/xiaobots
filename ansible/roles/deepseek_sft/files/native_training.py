"""Native-weight LoRA and trainable-parameter selection for DeepSeek SFT."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Wrap a frozen 2-D or grouped 3-D projection without changing its base output."""

    def __init__(self, base, rank=16, alpha=32):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        for parameter in base.parameters():
            parameter.requires_grad_(False)

        weight = base.weight
        if weight.ndim == 2:
            out, incoming = weight.shape
            self.grouped = False
            self.A = nn.Parameter(torch.randn(rank, incoming) / math.sqrt(incoming))
            self.B = nn.Parameter(torch.zeros(out, rank))
        elif weight.ndim == 3:
            groups, out, incoming = weight.shape
            self.grouped = True
            self.A = nn.Parameter(
                torch.randn(groups, rank, incoming) / math.sqrt(incoming)
            )
            self.B = nn.Parameter(torch.zeros(groups, out, rank))
        else:
            raise ValueError("LoRA expects a 2-D or grouped 3-D projection")

    def forward(self, x):
        result = self.base(x)
        values = x.float()
        if self.grouped:
            low = torch.einsum("gri,...gi->...gr", self.A, values)
            delta = torch.einsum("...gr,gor->...go", low, self.B)
        else:
            delta = F.linear(F.linear(values, self.A), self.B)
        return result + (delta * self.scale).to(result.dtype)


def inject_lora(model, targets, rank=16, alpha=32):
    """Inject by exact module name or suffix and return adapters by full name."""
    modules = dict(model.named_modules())
    adapters = {}
    for target in targets:
        matches = [
            (name, module) for name, module in modules.items()
            if name == target or name.endswith("." + target)
        ]
        if not matches:
            raise ValueError(f"LoRA target not found: {target}")
        for name, module in matches:
            if isinstance(module, LoRALinear):
                raise ValueError(f"LoRA already injected at {name}")
            if not hasattr(module, "weight"):
                raise ValueError(f"LoRA target has no weight: {name}")
            wrapped = LoRALinear(module, rank=rank, alpha=alpha)
            parent_name, _, child = name.rpartition(".")
            parent = modules[parent_name] if parent_name else model
            setattr(parent, child, wrapped)
            adapters[name] = wrapped
    return adapters


def set_trainable_mode(model, mode):
    """Select trainable parameters without materializing quantized base weights."""
    if mode not in {"lora", "dense", "full"}:
        raise ValueError(f"Unknown training mode: {mode}")

    if mode == "lora":
        for module in model.modules():
            is_adapter = isinstance(module, LoRALinear)
            for parameter in module.parameters(recurse=False):
                parameter.requires_grad_(is_adapter)
        for module in model.modules():
            if not isinstance(module, LoRALinear):
                for parameter in module.parameters(recurse=False):
                    parameter.requires_grad_(False)
        return

    blocked = ("engram", "vision", "dspark", "draft")
    if mode == "dense":
        # Routed ModuleLists are named "experts"; shared_expert remains trainable.
        routed = (".experts.", ".expert.")
        for name, parameter in model.named_parameters():
            lower = name.lower()
            is_routed = any(part in lower for part in routed) or lower.startswith("experts.")
            parameter.requires_grad_(
                not is_routed and not any(word in lower for word in blocked)
            )
        return
    for name, parameter in model.named_parameters():
        lower = name.lower()
        if not parameter.is_floating_point():
            parameter.requires_grad_(False)
            continue
        parameter.requires_grad_(not any(word in lower for word in blocked))
