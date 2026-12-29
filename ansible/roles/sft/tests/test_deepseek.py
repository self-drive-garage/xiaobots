import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "files"), str(Path(__file__).resolve().parent)]
import common
import deepseek
import small
from small import exact, sentences


class DeepSeekTest(small.ModelTests, unittest.TestCase):
    Model, reading_limit = deepseek.DeepSeek, "index_topk"

    @classmethod
    def setUpClass(cls):
        cls.path = small.write_deepseek(Path(cls.enterClassContext(tempfile.TemporaryDirectory())) / "base")
        cls.tokenizer = AutoTokenizer.from_pretrained(cls.path, local_files_only=True)

    def test_the_loss_matches_an_independent_implementation(self):
        """The reference values come from huggingface/transformers#48721, given these weights and raised to FP64."""
        for rounding, expected in ((False, 584.96671), (True, 582.03362)):
            with self.subTest(rounding=rounding), exact(rounding):
                losses = self.model(rank=4).losses(*sentences())
                self.assertEqual(len(losses), 95)
                self.assertAlmostEqual(losses.sum().item(), expected, delta=1e-4)

    def test_a_saved_model_reloads_to_the_same_losses(self):
        model = self.model(rank=4, learned=True)
        folder = self.path.with_name("merged")
        model.save(folder)
        with torch.no_grad():
            trained, base = model.losses(*sentences()), self.model().losses(*sentences())
            reloaded = self.model(folder).losses(*sentences())
        self.assertTrue(torch.equal(trained, reloaded))
        self.assertGreater((trained - base).abs().mean(), 1e-3)

        before, after = (json.loads((path / common.INDEX).read_text()) for path in (self.path, folder))
        self.assertEqual(set(after["weight_map"]), {name for name in before["weight_map"] if not name.endswith(".wo_a.scale")})
        size = 0
        for name, file in after["weight_map"].items():
            with safe_open(folder / file, "pt") as new, safe_open(self.path / file, "pt") as old:
                tensor = new.get_tensor(name)
                size += tensor.nbytes
                if name.endswith(".wo_a.weight"):
                    self.assertEqual(tensor.dtype, torch.bfloat16, name)
                else:
                    self.assertTrue(torch.equal(tensor.view(torch.uint8), old.get_tensor(name).view(torch.uint8)), name)
        self.assertEqual(after["metadata"]["total_size"], size)
        linked = {path.name for path in folder.iterdir() if path.is_symlink()}
        self.assertEqual(linked, {f"model-{part}.safetensors" for part in ("embed", "norm", "head", "table", "vision")})
        self.assertEqual((folder / "encoding/encoding.py").read_text(), small.DEEPSEEK_ENCODING)

    def test_an_untrained_model_saves_the_released_weights(self):
        folder = self.path.with_name("unchanged")
        self.model(rank=4).save(folder)
        with torch.no_grad():
            self.assertTrue(torch.equal(self.model(folder).losses(*sentences()), self.model().losses(*sentences())))

    def test_similar_words_share_a_memory_entry(self):
        token_map, count = deepseek.Engram.merge_similar_tokens(self.tokenizer)
        upper, lower, other = (token_map[self.tokenizer.convert_tokens_to_ids(letter)] for letter in "Aab")
        self.assertEqual(upper, lower)
        self.assertNotEqual(upper, other)
        self.assertEqual(sorted(set(token_map)), list(range(count)))


if __name__ == "__main__":
    unittest.main()
