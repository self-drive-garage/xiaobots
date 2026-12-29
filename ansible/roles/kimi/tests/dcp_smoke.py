"""CUDA regression for the SM120 attention adapter in the Hyperflare image."""
from types import SimpleNamespace

import torch
from sm120_dcp import KimiSM120Impl
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import FlashInferMLASparseSM120Impl
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import FlashInferMLASparseSM120Backend


def relative(a, b):
    return ((a - b).norm() / b.norm()).item()


def main():
    assert FlashInferMLASparseSM120Backend.get_impl_cls() is KimiSM120Impl
    torch.manual_seed(1709)
    # 512 FP8 latent values, 4 unit FP32 scales and 64 BF16 position values.
    device = "cuda"
    latent = torch.randn(2048, 512, device=device).to(torch.float8_e4m3fn)
    scales = torch.ones(2048, 4, device=device)
    pos = torch.randn(2048, 64, dtype=torch.bfloat16, device=device)
    packed = torch.cat([x.view(torch.uint8) for x in (latent, scales, pos)], dim=1)
    keys = torch.cat([latent.float(), pos.float()], dim=1)
    impl = SimpleNamespace(
        num_heads=12, _workspace_buffer=None, qk_nope_head_dim=128, kv_lora_rank=512,
        qk_rope_head_dim=64, scale=192 ** -0.5, kv_scale_format="pow2_fp32",
    )
    for tokens in (1, 64):
        # 12 query heads per rank, gathered over a group of four ranks.
        q = torch.randn(tokens, 48, 576, device=device, dtype=torch.bfloat16)
        lengths = (torch.linspace(1, 2048, tokens, device=device).int() if tokens > 1
                   else torch.tensor([2047], device=device))
        scores = (q.float() @ keys.T) * impl.scale
        scores.masked_fill_(torch.arange(2048, device=device) >= lengths[:, None, None], -torch.inf)
        ref = scores.softmax(-1) @ latent.float()
        idx = torch.arange(2048, device=device, dtype=torch.int32).expand(tokens, -1)
        parts, lses = [], []
        for rank in range(4):
            count = ((lengths + 3 - rank) // 4).int()
            topk = torch.where(idx < count[:, None], idx, -1)
            cache = packed[rank::4].contiguous().view(-1, 64, 656)
            out, lse = KimiSM120Impl._forward_mqa_kernel(
                impl, q, cache, topk, count, layer=None, block_size=64, is_decode=tokens == 1
            )
            parts.append(out.float())
            lses.append(lse)
        actual = (torch.stack(parts) * torch.stack(lses).softmax(0).unsqueeze(-1)).sum(0)
        full_topk = torch.where(idx < lengths[:, None], idx, -1)
        baseline = torch.cat([
            FlashInferMLASparseSM120Impl._run_mqa_kernel(
                impl, part.contiguous(), packed.view(-1, 64, 656), full_topk
            ) for part in q.chunk(4, dim=1)
        ], dim=1).float()

        base_error = relative(baseline, ref)
        error = relative(actual, ref)
        delta = relative(actual, baseline)
        print(f"SM120 rows={tokens} relative L2: baseline vs FP32={base_error:.5f}, "
              f"DCP4 vs FP32={error:.5f}, DCP4 vs baseline={delta:.5f}", flush=True)
        if not (delta < 0.015 and error < base_error + 0.005 and error < 0.06):
            raise RuntimeError("Sharded sparse attention diverged from the original kernel")


if __name__ == "__main__":
    main()
