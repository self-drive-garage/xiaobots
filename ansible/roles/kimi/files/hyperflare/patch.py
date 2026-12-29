"""Install the Kimi-specific changes in the pinned vLLM image at build time."""
import sys
from pathlib import Path


def patch(source):
    # Only the text decoder, expert mapping and checkpoint entry point change.
    # Refuse an unfamiliar upstream layout instead of allocating both models.
    def edit(start, end, replacement):
        nonlocal source
        if source.count(start) != 1:
            raise ValueError(f"Unexpected Kimi source at {start!r}")
        before, after = source.split(start)
        _, marker, tail = after.partition(end)
        if not marker:
            raise ValueError(f"Missing Kimi source marker {end!r}")
        source = before + replacement + marker + tail

    edit("            self.block_sparse_moe = KimiMoE(\n", "            self.mlp = self.block_sparse_moe",
         """            from hyperflare_kimi import HyperflareMoE
            self.block_sparse_moe = HyperflareMoE(layer_idx)
""")
    edit("        use_mega_moe = any(\n", "        params_dict = dict(self.named_parameters())",
         "        use_mega_moe = False\n"
         "        expert_params_mapping = []  # Loaded directly by Hyperflare.\n")
    edit("    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):\n"
         "        loader = AutoWeightsLoader(self)\n"
         "        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)", "\n",
         """    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        from hyperflare_kimi import load_stage
        return load_stage(self, AutoWeightsLoader(self))""")
    compile(source, "model.py", "exec")
    return source


if __name__ == "__main__":
    model = Path(sys.argv[1]) / "models/kimi_k3/nvidia/model.py"
    model.write_text(patch(model.read_text()))

    backend = Path(sys.argv[1]) / "v1/attention/backends/mla/flashinfer_mla_sparse.py"
    source = backend.read_text()
    original = """        from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
            FlashInferMLASparseSM120Impl,
        )

        return FlashInferMLASparseSM120Impl"""
    if source.count(original) != 1:
        raise ValueError("Unexpected FlashInfer SM120 backend")
    source = source.replace(original, "        from sm120_dcp import KimiSM120Impl\n\n        return KimiSM120Impl")
    compile(source, str(backend), "exec")
    backend.write_text(source)

    # The upstream gather buffer budgets multiple sequences, 16 full
    # contexts at 512K. A single request can gather at most one context.
    dsa = model.with_name("dsa.py")
    source = dsa.read_text()
    original = "        self.max_total_seq_len = v32_indexer.get_max_prefill_buffer_size(vllm_config)"
    if source.count(original) != 1:
        raise ValueError("Unexpected Kimi indexer workspace")
    source = source.replace(original, original + """
        if (vllm_config.scheduler_config.max_num_seqs == 1
                and vllm_config.parallel_config.decode_context_parallel_size == 4):
            self.max_total_seq_len = self.max_model_len""")
    compile(source, str(dsa), "exec")
    dsa.write_text(source)
