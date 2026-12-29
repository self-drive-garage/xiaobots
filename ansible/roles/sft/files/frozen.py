"""The FP8 and FP4 arithmetic of the released DeepSeek V4.1 weights, with gradients for its inputs.

The rules follow the MIT-licensed reference kernels that ship with the checkpoint (inference/kernel.py).
Rounding has no useful derivative, so every rounding step passes its gradient straight through.
"""
from functools import lru_cache

import torch

import common

LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


class Rounded(torch.autograd.Function):
    """The rounded value going forward, the unchanged gradient going back."""

    @staticmethod
    def forward(ctx, x, rule):
        return rule(x).to(x.dtype)

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


def scale_of_two(x):
    """The smallest power of two that is at least x."""
    fraction, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - (fraction == 0.5).int())


def fp8(x):
    """E4M3 in groups of 32 that share a power-of-two scale."""
    def rule(x):
        groups = x.float().unflatten(-1, (-1, 32))
        scale = scale_of_two(groups.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448)
        return ((groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale).flatten(-2)
    return Rounded.apply(x, rule)


def fp4(x, group, scale_format):
    """E2M1 in groups that share an E8M0 (power of two) or E4M3 scale."""
    def rule(x):
        groups = x.float().unflatten(-1, (-1, group))
        largest = groups.abs().amax(-1, keepdim=True)
        if scale_format == "e4m3":
            scale = (largest.clamp_min(6 * 2.0**-9) / 6).to(torch.float8_e4m3fn).float()
        else:
            scale = scale_of_two(largest.clamp_min(6 * 2.0**-126) / 6)
        value = (groups / scale).clamp(-6, 6)
        step = 0.5 * (1 + (value.abs() >= 2).float() + 2 * (value.abs() >= 4).float())
        return (torch.round(value / step) * step * scale).flatten(-2)
    return Rounded.apply(x, rule)


def merge(weight, a, b):
    """Add an adapter to its weight in the precision that is saved and served."""
    return Rounded.apply(weight.to(common.WIDE) + common.SCALE * (b @ a), lambda x: x.to(common.NARROW)).to(common.NARROW)


def unpack_fp8(weight, scale):
    """Dense weights with one scale per 32 x 32 block. BF16 holds every product exactly."""
    scale = scale.float().repeat_interleave(32, 0).repeat_interleave(32, 1)
    return (weight.float() * scale[:weight.shape[0], :weight.shape[1]]).to(common.NARROW)


@lru_cache
def byte_values(device, dtype):
    """The two values that each possible byte holds, low half first."""
    levels = torch.tensor(LEVELS + tuple(-x for x in LEVELS), dtype=dtype, device=device)
    return torch.stack((levels.repeat(16), levels.repeat_interleave(16)), -1)


def unpack_fp4(weight, scale):
    """Expert weights, with one scale per 32 values. Also exact."""
    values = torch.nn.functional.embedding(weight.view(torch.uint8).int(), byte_values(weight.device, common.NARROW)).flatten(-2)
    return (values.unflatten(-1, (-1, 32)) * scale.float().to(common.NARROW).unsqueeze(-1)).flatten(-2)


class ExpertLinear(torch.autograd.Function):
    """Multiply by a packed expert weight. The weight is unpacked for each pass and never kept."""

    @staticmethod
    def forward(ctx, x, weight, scale):
        ctx.weight, ctx.scale = weight, scale
        return x @ unpack_fp4(weight, scale).T

    @staticmethod
    def backward(ctx, gradient):
        return gradient @ unpack_fp4(ctx.weight, ctx.scale), None, None
