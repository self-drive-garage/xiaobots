import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Install torch to run native training tests: {error}") from error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "files"))
from native_training import LoRALinear, inject_lora, set_trainable_mode
from streamed_experts import ExpertStream, BucketStore, pack_mxfp4, unpack_mxfp4


class Shared(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = torch.nn.Linear(4, 6)
        self.w2 = torch.nn.Linear(6, 4)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.wq_a = torch.nn.Linear(4, 4)
        self.shared = Shared()
        self.experts = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(2)])
        self.engram = torch.nn.Parameter(torch.ones(4))
        self.vision = torch.nn.Linear(4, 4)
        self.head = torch.nn.Linear(4, 8)


class NativeTrainingTest(unittest.TestCase):
    def test_lora_is_exact_initially_and_only_adapter_trains(self):
        base = torch.nn.Linear(4, 3)
        original = base.weight.detach().clone()
        wrapped = LoRALinear(base, rank=2, alpha=4)
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 10
        self.assertTrue(torch.equal(wrapped(x), base(x)))
        self.assertFalse(base.weight.requires_grad)
        wrapped(x).sum().backward()
        self.assertIsNotNone(wrapped.B.grad)
        self.assertIsNone(base.weight.grad)
        self.assertTrue(torch.equal(base.weight, original))
        self.assertEqual(wrapped.scale, 2.0)

    def test_injection_targets_only_attention_and_shared_expert(self):
        model = Toy()
        adapters = inject_lora(model, ["wq_a", "shared.w1"], rank=2)
        self.assertEqual(set(adapters), {"wq_a", "shared.w1"})
        self.assertIsInstance(model.wq_a, LoRALinear)
        self.assertIsInstance(model.shared.w1, LoRALinear)
        self.assertIsInstance(model.experts[0], torch.nn.Linear)
        set_trainable_mode(model, "lora")
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        self.assertTrue(trainable)
        self.assertTrue(all(".A" in name or ".B" in name for name in trainable))

    def test_dense_mode_excludes_routed_engram_and_vision(self):
        model = Toy()
        set_trainable_mode(model, "dense")
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        self.assertIn("wq_a.weight", trainable)
        self.assertIn("shared.w1.weight", trainable)
        self.assertIn("head.weight", trainable)
        self.assertFalse(any(name.startswith("experts") for name in trainable))
        self.assertFalse(any(name.startswith("vision") for name in trainable))
        self.assertNotIn("engram", trainable)

    def test_grouped_lora_supports_deepseek_wo_a(self):
        class Grouped(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(2, 3, 4) / 10)

            def forward(self, x):
                return torch.einsum("goi,...gi->...go", self.weight, x)

        base = Grouped()
        wrapped = LoRALinear(base, rank=2)
        x = torch.randn(5, 2, 4)
        self.assertEqual(wrapped(x).shape, (5, 2, 3))
        self.assertTrue(torch.equal(wrapped(x), base(x)))
        wrapped(x).square().mean().backward()
        self.assertEqual(wrapped.A.shape, (2, 2, 4))
        self.assertEqual(wrapped.B.shape, (2, 3, 2))


class MXFP4Test(unittest.TestCase):
    def test_known_e2m1_values_round_trip_exactly(self):
        values = np.array([[0, .5, 1, 1.5, 2, 3, 4, 6, -1, -4]], dtype=np.float32)
        packed, scales = pack_mxfp4(values, group_size=32)
        restored = unpack_mxfp4(packed, scales, values.shape)
        np.testing.assert_array_equal(restored, values)
        self.assertEqual(packed.dtype, np.uint8)
        self.assertEqual(scales.dtype, np.uint8)

    def test_odd_width_is_padded_and_restored(self):
        values = np.random.default_rng(4).normal(size=(3, 65)).astype(np.float32)
        packed, scales = pack_mxfp4(values)
        restored = unpack_mxfp4(packed, scales, values.shape)
        self.assertEqual(packed.shape, (3, 48))
        self.assertEqual(scales.shape, (3, 3))
        self.assertEqual(restored.shape, values.shape)
        self.assertTrue(np.isfinite(restored).all())


class StreamedExpertTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.nvme = root / "nvme"
        self.host = root / "host"
        self.store = BucketStore(self.nvme, self.host)
        self.native = np.arange(12, dtype=np.float32).reshape(3, 4) / 100

    def test_bucket_uses_fp32_host_master_and_bf16_nvme_moments(self):
        bucket = self.store.create("layer0.expert3", self.native)
        self.assertEqual(bucket.master.dtype, np.float32)
        self.assertEqual(bucket.master_path.parent, self.host)
        self.assertEqual(bucket.moments.dtype, np.uint16)
        self.assertEqual(bucket.moments_path.parent, self.nvme)
        np.testing.assert_array_equal(bucket.master, self.native)
        self.assertEqual(bucket.moments.shape, (2, 3, 4))

    def test_adam_update_is_real_and_persistent(self):
        self.store.create("e", self.native)
        grad = np.full_like(self.native, .25)
        first = self.store.update("e", grad, lr=.01, step=1)
        second = self.store.update("e", grad, lr=.01, step=2)
        reopened = self.store.open("e")
        self.assertLess(first.mean(), self.native.mean())
        self.assertTrue(np.all(second < first))
        np.testing.assert_array_equal(reopened.master, second)
        self.assertEqual(reopened.moments.dtype, np.uint16)
        self.assertTrue(np.isfinite(reopened.master).all())

    def test_stream_touches_only_active_one_at_a_time_and_publishes(self):
        stream = ExpertStream(self.store)
        stream.record("e0", self.native)
        stream.record("e1", self.native * 2)
        stream.submit("e0", np.ones_like(self.native))
        stream.submit("e1", np.ones_like(self.native) * .5)
        published = []
        peak = []

        def publish(key, master, packed):
            peak.append(len(stream.store.open_cache))
            published.append(key)
            self.assertEqual(master.shape, self.native.shape)
            self.assertEqual(packed[0].dtype, np.uint8)

        metrics = stream.step(publish=publish, lr=.001)
        self.assertEqual(sorted(published), ["e0", "e1"])
        self.assertEqual(max(peak), 1)
        self.assertEqual(metrics["buckets"], 2)
        self.assertEqual(stream.step_number, 1)
        self.assertFalse((self.nvme / "e0.grad").exists())
        manifest = json.loads((self.nvme / "manifest.json").read_text())
        self.assertEqual(manifest["step"], 1)
        self.assertEqual(sorted(manifest["buckets"]), ["e0", "e1"])

    def test_memory_budget_does_not_require_bf16_checkpoint(self):
        stream = ExpertStream(self.store)
        budget = stream.memory_budget(
            parameters=552e9,
            native_checkpoint_bytes=510e9,
            host_available=2.2 * 2**40,
            nvme_available=2.8e12,
        )
        self.assertTrue(budget["fits"])
        self.assertFalse(budget["needs_bf16_checkpoint"])
        self.assertLess(budget["master_per_node"], 2.2 * 2**40)
        self.assertLess(budget["moments_per_node"] + 510e9, 2.8e12)


if __name__ == "__main__":
    unittest.main()
