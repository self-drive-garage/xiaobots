import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "files"))

from deepseek_v41_conversion import DEEPSEEK_V41_RENAMES, rename_native_key
from native_fit import native_device_map


class NativeConversionTest(unittest.TestCase):
    def test_deepseek_native_names_match_upstream_contract(self):
        cases = {
            "embed.weight": "embed_tokens.weight",
            "head.weight": "lm_head.weight",
            "layers.0.attn_norm.weight": "layers.0.input_layernorm.weight",
            "layers.0.ffn_norm.weight": "layers.0.post_attention_layernorm.weight",
            "layers.0.attn.wq_a.weight": "layers.0.self_attn.q_a_proj.weight",
            "layers.0.attn.q_norm.weight": "layers.0.self_attn.q_a_norm.weight",
            "layers.0.attn.wkv.weight": "layers.0.self_attn.kv_proj.weight",
            "layers.0.attn.wq_b.weight": "layers.0.self_attn.q_b_proj.weight",
            "layers.0.attn.wo_a.weight": "layers.0.self_attn.o_a_proj.weight",
            "layers.0.attn.attn_sink": "layers.0.self_attn.sinks",
            "layers.0.hc_attn_fn": "layers.0.attn_hc.fn",
            "layers.0.hc_ffn_base": "layers.0.ffn_hc.base",
            "layers.0.ffn.gate.bias": "layers.0.mlp.gate.e_score_correction_bias",
            "layers.0.ffn.gate.bias_vl": "layers.0.mlp.gate.e_score_correction_bias_vl",
            "layers.0.ffn.shared_experts.w1.weight": (
                "layers.0.mlp.shared_experts.gate_proj.weight"
            ),
            "layers.0.ffn.shared_experts.w2.weight": (
                "layers.0.mlp.shared_experts.down_proj.weight"
            ),
            "layers.0.ffn.shared_experts.w3.weight": (
                "layers.0.mlp.shared_experts.up_proj.weight"
            ),
            "layers.14.attn.compressor.wkv.weight": (
                "layers.14.self_attn.compressor.kv_proj.weight"
            ),
            "layers.14.attn.compressor.wgate.weight": (
                "layers.14.self_attn.compressor.gate_proj.weight"
            ),
            "layers.14.attn.compressor.norm.weight": (
                "layers.14.self_attn.compressor.kv_norm.weight"
            ),
            "layers.14.attn.indexer.wk.weight": (
                "layers.14.self_attn.indexer.k_proj.weight"
            ),
            "layers.14.attn.indexer.wq_b.weight": (
                "layers.14.self_attn.indexer.q_b_proj.weight"
            ),
            "layers.1.engram.embed.weight": "engram_tables.1.weight",
            "layers.1.engram.embed.scale": "engram_tables.1.weight_scale_inv",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(rename_native_key(source), expected)

    def test_native_device_map_balances_layers_and_keeps_engram_host(self):
        devices = native_device_map()
        layers = [key for key in devices if key.startswith("model.layers.")]
        self.assertEqual(len(layers), 40)
        for gpu in range(8):
            assigned = [key for key in layers if devices[key] == gpu]
            self.assertEqual(len(assigned), 5)
        self.assertEqual(devices["model.engram_tables"], "cpu")
        self.assertEqual(devices["model.embed_tokens"], 0)
        self.assertEqual(devices["model.norm"], 0)
        self.assertEqual(devices["lm_head"], 0)

    def test_rename_order_is_explicit_and_complete(self):
        self.assertEqual(len(DEEPSEEK_V41_RENAMES), 29)
        self.assertEqual(DEEPSEEK_V41_RENAMES[0][0], r"^layers\.(\d+)\.engram\.embed\.")
        self.assertEqual(DEEPSEEK_V41_RENAMES[0][1], r"engram_tables.\1.")
        for source, target in DEEPSEEK_V41_RENAMES:
            self.assertIsInstance(source, str)
            self.assertIsInstance(target, str)
            re.compile(source)


if __name__ == "__main__":
    unittest.main()
