"""Join vLLM's sparse DCP planner to FlashInfer's packed SM120 attention."""
import torch
from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLACommonImpl
from vllm.utils.flashinfer import flashinfer_trtllm_batch_decode_with_kv_cache_mla
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    _finish_dcp_partials,
    _get_workspace_buffer,
)
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import FlashInferMLASparseSM120Impl
from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view, prepare_sparse_mla_safe_lengths


class KimiSM120Impl(FlashInferMLASparseSM120Impl):
    supports_dcp = True
    can_return_lse_for_decode = True
    lse_base_on_e = True

    def forward_mqa(self, q, kv_cache, attn_metadata, layer):
        if self.dcp_world_size == 1:
            return super().forward_mqa(q, kv_cache, attn_metadata, layer)
        # Common vLLM code filters the global top-2048 to slots owned by
        # this rank and compacts them, accounting for packed block strides.
        return SparseMLACommonImpl.forward_mqa(self, q, kv_cache, attn_metadata, layer)

    def _forward_mqa_kernel(self, q, kv_cache, topk_indices, valid_counts, *, layer, block_size, is_decode):
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        rows, _ = flat_kv_row_view(kv_cache, block_size)
        # A rank may own no selected keys, particularly for the first few
        # tokens. Give the kernel a valid dummy slot, then exclude its mass.
        lengths = prepare_sparse_mla_safe_lengths(topk_indices, valid_counts)
        out, lse = flashinfer_trtllm_batch_decode_with_kv_cache_mla(
            query=q.unsqueeze(1),
            kv_cache=rows.view(torch.uint8).view(-1, 1, 64, rows.shape[-1]),
            workspace_buffer=_get_workspace_buffer(q.device),
            qk_nope_head_dim=self.qk_nope_head_dim,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            block_tables=topk_indices.unsqueeze(1),
            seq_lens=lengths,
            max_seq_len=topk_indices.shape[1],
            bmm1_scale=self.scale,
            sparse_mla_top_k=topk_indices.shape[1],
            kv_scale_format=self.kv_scale_format,
            return_lse=True,
            return_lse_base="basee",
        )
        out = out.squeeze(1)
        _finish_dcp_partials(out, lse, valid_counts)
        return out, lse
