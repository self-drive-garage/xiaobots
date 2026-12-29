"""Run one tensor-parallel shard of Hyperflare's MXFP4 SiTU experts."""

import torch
from b12x.moe import fused_moe


class RoutedExperts:
    """One eager executor per GPU. The caller reduces the BF16 partials."""

    def __init__(self, device):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Hyperflare experts require a CUDA device")
        self.device = device if device.index is not None else torch.device("cuda", torch.cuda.current_device())
        self._plans = {}
        self._scratch = None
        self._stream = None

    def __call__(self, experts, latent, ids, weights):
        rows = latent.shape[0]
        if not 1 <= rows <= 64 or latent.shape != (rows, experts.hidden_size):
            raise ValueError("Expected 1 to 64 rows of Kimi latent activations")
        if (ids.ndim != 2 or ids.shape[0] != rows or ids.shape != weights.shape
                or not 1 <= ids.shape[1] <= experts.num_experts):
            raise ValueError("Each token needs matching expert IDs and routing weights")
        if (latent.dtype, ids.dtype, weights.dtype) != (torch.bfloat16, torch.int32, torch.float32):
            raise TypeError("Expected BF16 activations, int32 expert IDs and float32 routing weights")
        if any(t.device != self.device for t in (experts, latent, ids, weights)):
            raise ValueError("Expert weights and inputs must share the local CUDA device")

        # b12x's eager API binds the underlying prepared tensors to a shape
        # plan. Keep only plans across layers, never a previous layer's binding.
        packed = experts._impl
        if (experts.plan.scale_compression != "csf" or packed.nvfp4_csf is None
                or packed.plan.source_format != "fp4_e8m0_k32" or packed.plan.activation != "situ"):
            raise ValueError("Expected Hyperflare MXFP4 SiTU experts with compressed scales")
        key = (rows, ids.shape[1])
        if key not in self._plans:
            self._plans[key] = fused_moe.plan(fused_moe.Caps(
                max_tokens=rows, num_topk=ids.shape[1], device=self.device,
                weight_plan=packed.plan, quant_mode="w4a16",
            ))
        plan = self._plans[key]

        # All local layers reuse the same scale expansion buffers and a
        # single byte workspace. Order stream changes without a CPU barrier.
        stream = torch.cuda.current_stream(self.device)
        (spec,) = plan.scratch_specs()
        if self._scratch is None or self._scratch.numel() < spec.nbytes:
            self._scratch = torch.empty(spec.shape, dtype=spec.dtype, device=self.device)
        if self._stream is not None and stream != self._stream:
            stream.wait_stream(self._stream)
            self._scratch.record_stream(stream)
        self._stream = stream
        binding = fused_moe.bind(
            plan, scratch=self._scratch, a=latent.contiguous(), experts=packed,
            topk_ids=ids.contiguous(), topk_weights=weights.contiguous(),
            output=torch.empty_like(latent, memory_format=torch.contiguous_format),
            input_scales_static=True, a4_prefill=False,
        )
        return fused_moe.run(binding=binding)
