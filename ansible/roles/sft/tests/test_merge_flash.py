"""CPU-only Flash export checks. Run with torch and safetensors from the training image."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "files"))
import merge_flash as flash

try:
    import torch
    from safetensors.torch import load_file, save_file
except ImportError:
    torch = None


PATTERN = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"


class Layout(unittest.TestCase):
    def test_production_layout(self):
        manifest = Path(__file__).parents[2] / "mistral_model/files/manifest.json"
        pinned = json.loads(manifest.read_text())
        self.assertEqual(hashlib.sha256(json.dumps(pinned, sort_keys=True).encode()).hexdigest(), flash.MANIFEST)
        self.assertEqual({item["path"] for item in pinned["files"]}, flash.ASSETS)
        plan = dict(flash.projections(PATTERN))
        self.assertEqual(len(plan), 289)
        self.assertEqual(len({k for targets in plan.values() for k in targets}), 489)
        self.assertEqual(plan["model.language_model.layers.6.moe.fc1_latent_proj"], ["layers.7.routed_expert_down_proj"])
        self.assertEqual(plan["model.language_model.layers.55.mlp.down_proj"], ["layers.91.ffn.ffn.w2"])
        self.assertEqual(plan["mtp.layers.0.self_attn.q_proj"], ["mtp_layers.0.attention.wq"])


@unittest.skipIf(torch is None, "requires training dependencies")
class Adapter(unittest.TestCase):
    def test_inverse_of_nemo_householder_major(self):
        released = [torch.arange(width * 2).view(width, 2) for _, width in flash.GDP]
        # Independent forward transformation from the pinned NeMo checkpoint loader.
        packed = torch.cat([t.unflatten(0, (40, 3, -1)).transpose(0, 1).flatten(0, 2)
                            if i in (1, 2, 4) else t for i, t in enumerate(released)])
        for actual, expected in zip(flash.split_gdp(packed), released, strict=True):
            self.assertTrue(torch.equal(actual, expected))

    def test_chunked_projection_and_rejected_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.safetensors"
            a = torch.arange(256 * 3).float().view(256, 3)
            b = torch.arange(1025 * 256).float().view(1025, 256) % 13
            base = torch.ones(1025, 3, dtype=torch.bfloat16)
            save_file({"proj": base}, path)
            with self.assertRaisesRegex(ValueError, "Unexpected base tensor"):
                flash.patch_shard(path, [("proj", (a, b[:-1]))])
            flash.patch_shard(path, [("proj", (a, b))])
            self.assertTrue(torch.equal(load_file(path)["proj"], (base.float() + 2 * (b @ a)).bfloat16()))

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, checkpoint, output = root / "base", root / "checkpoint", root / "export"
            base.mkdir()
            checkpoint.mkdir()
            with patch.object(flash, "GDP", (("wo_gate", 1), ("wv", 240), ("wk", 120),
                                             ("wq", 2), ("w_beta", 120), ("w_decay", 1))):
                weights, adapter = {}, {}
                for source, targets in flash.projections(PATTERN):
                    widths = [width for _, width in flash.GDP] if len(targets) > 1 else [3]
                    for target, width in zip(targets, widths, strict=True):
                        weights[target + ".weight"] = torch.ones(width, 2, dtype=torch.bfloat16)
                    adapter[flash.PREFIX + source + ".lora_A.weight"] = torch.ones(256, 2)
                    adapter[flash.PREFIX + source + ".lora_B.weight"] = torch.full((sum(widths), 256), 1. / 256)
                frozen = "layers.5.experts.0.w1.weight"
                weights[frozen] = torch.tensor([17, 8], dtype=torch.uint8)
                index = {}
                for i, shard in enumerate(sorted(flash.SHARDS)):
                    part = {k: weights[k] for k in list(weights)[i::len(flash.SHARDS)]}
                    save_file(part, base / shard)
                    index.update(dict.fromkeys(part, shard))
                for name in flash.ASSETS - flash.SHARDS:
                    (base / name).write_text(name)
                (base / flash.INDEX).write_text(json.dumps({"weight_map": index}))
                (base / "params.json").write_text(json.dumps({"hybrid_layer_pattern": PATTERN}))
                info = dict(manifest_sha256=flash.MANIFEST, verified=flash.fingerprints(base))
                (base / ".mistral-complete.json").write_text(json.dumps(info))
                config = checkpoint / "adapter_config.json"
                for rank, alpha in [(16, 32), (256, 32)]:
                    config.write_text(json.dumps(dict(peft_type="LORA", r=rank, lora_alpha=alpha, bias="none")))
                    with self.assertRaisesRegex(ValueError, "rank-256, alpha-512"):
                        flash.merge(base, checkpoint, output)
                config.write_text(json.dumps(dict(peft_type="LORA", r=256, lora_alpha=512, bias="none")))
                save_file(adapter, checkpoint / flash.ADAPTER)
                expected_hash = hashlib.sha256((checkpoint / flash.ADAPTER).read_bytes()).hexdigest()
                with patch.object(Path, "read_bytes", side_effect=AssertionError("whole-file adapter read")):
                    flash.merge(base, checkpoint, output, "run-1")
                    state = flash.check(output, checkpoint, "run-1")
                self.assertEqual(state["adapter_sha256"], expected_hash)
                self.assertEqual((state["rank"], state["alpha"]), (256, 512))
                self.assertEqual(state["changed_elements"], sum(t.numel() for k, t in weights.items() if k != frozen))
                for shard in flash.SHARDS:
                    for k, value in load_file(output / shard).items():
                        self.assertTrue(torch.equal(value, weights[k] if k == frozen else weights[k] + 2))
                    for k, value in load_file(base / shard).items():
                        self.assertTrue(torch.equal(value, weights[k]))
                with self.assertRaises(FileExistsError):
                    flash.merge(base, checkpoint, output)
                with self.assertRaises(ValueError):
                    flash.check(output, checkpoint, "run-2")
                adapter["unknown"] = torch.ones(1)
                save_file(adapter, checkpoint / flash.ADAPTER)
                with self.assertRaisesRegex(ValueError, "Different adapter"):
                    flash.check(output, checkpoint)
                (output / "tekken.json").write_text("changed")
                with self.assertRaises(ValueError):
                    flash.check(output)
                with self.assertRaisesRegex(ValueError, "Unexpected LoRA"):
                    flash.merge(base, checkpoint, root / "invalid")
                self.assertFalse((root / "invalid").exists())
                del adapter["unknown"]
                key = next(iter(adapter))
                adapter[key] = adapter[key][:16].clone()
                save_file(adapter, checkpoint / flash.ADAPTER)
                with self.assertRaisesRegex(ValueError, "Wrong rank"):
                    flash.merge(base, checkpoint, root / "invalid")
                del adapter[key]
                save_file(adapter, checkpoint / flash.ADAPTER)
                with self.assertRaisesRegex(ValueError, "Unexpected LoRA"):
                    flash.merge(base, checkpoint, root / "invalid")


if __name__ == "__main__":
    unittest.main()
