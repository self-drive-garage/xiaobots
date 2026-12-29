import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import load_file, save_file

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "files"), str(Path(__file__).resolve().parent)]
import common
import qwen
import small
from small import exact, sentences


class QwenTest(small.ModelTests, unittest.TestCase):
    Model, tokenizer, reading_limit = qwen.Qwen, None, "indexer_budget"

    @classmethod
    def setUpClass(cls):
        cls.path = small.write_qwen(Path(cls.enterClassContext(tempfile.TemporaryDirectory())) / "base")

    def test_the_loss_matches_the_official_implementation(self):
        """The reference value comes from Qwen4MoeForCausalLM in Transformers, given these weights and raised to FP64."""
        ids, labels = sentences()
        ids[0, 20:22] = 2  # An end-of-text token cuts the n-grams that would reach across it.
        with exact():
            losses = self.model(rank=4).losses(ids, labels)
        self.assertEqual(len(losses), 95)
        self.assertAlmostEqual(losses.sum().item(), 549.93767, delta=1e-4)

    def test_linear_attention_carries_its_memory_from_chunk_to_chunk(self):
        with exact(), torch.no_grad():
            model = self.model()
            whole = model.losses(*sentences())  # All tokens fit into one chunk.
            with mock.patch.object(qwen, "CHUNK", 16):
                parts = model.losses(*sentences())
        torch.testing.assert_close(whole, parts)

    def test_a_saved_adapter_reloads_to_the_same_losses(self):
        model = self.model(rank=4, learned=True)
        folder = self.path.with_name("adapter")
        model.save(folder)
        with torch.no_grad():
            trained, base = model.losses(*sentences()), self.model().losses(*sentences())
            reloaded = qwen.Qwen.saved_candidate(self.path, folder, None, ["cpu"]).losses(*sentences())
        self.assertTrue(torch.equal(trained, reloaded))
        self.assertGreater((trained - base).abs().mean(), 1e-3)
        saved, config = load_file(folder / "adapter_model.safetensors"), json.loads((folder / "adapter_config.json").read_text())
        self.assertEqual(config["lora_alpha"] / config["r"], common.SCALE)
        weights = json.loads((self.path / common.INDEX).read_text())["weight_map"]
        for name, tensor in saved.items():  # Both halves of every pair that llama.cpp stores as one are there.
            module, half, _ = name.removeprefix("base_model.model.").rsplit(".", 2)
            self.assertIn(f"{module}.weight", weights)
            self.assertIn(module.split(".")[-1], config["target_modules"])
            self.assertEqual(tensor.shape[0 if half == "lora_A" else 1], 4)
        self.assertEqual(len(saved), 2 * (4 * 5 + 2 * 4))

    def test_an_unsuitable_checkpoint_is_refused(self):
        folder = small.write_qwen(self.path.with_name("other"))
        config = json.loads((folder / "config.json").read_text())
        table = load_file(folder / "model-table.safetensors")
        save_file({name: t[:-9].clone() for name, t in table.items()}, folder / "model-table.safetensors")
        with self.assertRaisesRegex(ValueError, "n-gram table"):
            self.Model.check(folder, None, [[9, 10]])
        (folder / "config.json").write_text(json.dumps({**config, "quantization_config": {}}))
        with self.assertRaisesRegex(ValueError, "not the unrounded Qwen4 layout"):
            self.Model.check(folder, None, [[9, 10]])


if __name__ == "__main__":
    unittest.main()
