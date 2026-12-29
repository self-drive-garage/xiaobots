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
