import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "files"))
from native_fit import ExpertComputation, dequant_fp4, merge_lora, supervised_example
from native_training import LoRALinear
from streamed_experts import ExpertStream, BucketStore, pack_mxfp4


class NativeFitTest(unittest.TestCase):
    def test_native_fp4_matches_numpy_packing(self):
        values = torch.tensor([[0., .5, 1., 1.5, 2., 3., 4., 6., -1., -4.]])
        packed, scales = pack_mxfp4(values.numpy())
        restored = dequant_fp4(torch.from_numpy(packed), torch.from_numpy(scales), values.shape)
        torch.testing.assert_close(restored, values, rtol=0, atol=0)

    def test_hf_native_fp4_unpacks_to_the_logical_shape(self):
        levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
        values = levels.repeat(16).reshape(2, 64)
        packed, scales = pack_mxfp4(values.numpy())
        self.assertEqual(packed.shape, (2, 32))
        logical_shape = (packed.shape[0], packed.shape[1] * 2)
        restored = dequant_fp4(torch.from_numpy(packed), torch.from_numpy(scales), logical_shape)
        torch.testing.assert_close(restored, values, rtol=0, atol=0)

    def test_streamed_binding_freezes_native_expert_parameters(self):
        from types import SimpleNamespace
        from native_fit import install_streamed_experts

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = torch.nn.Linear(64, 6)
                self.experts = torch.nn.Module()
                # HF packs two E2M1 values per I8 element: logical hidden=64,
                # fused w1/w3 rows=64, and packed input columns=32.
                self.experts.gate_up_proj = torch.nn.Parameter(torch.zeros(2, 64, 32))
                self.experts.down_proj = torch.nn.Parameter(torch.zeros(2, 64, 16))
                self.experts.gate_up_proj_scale_inv = torch.ones(2, 64, 2)
                self.experts.down_proj_scale_inv = torch.ones(2, 64, 1)
                self.shared_experts = torch.nn.Identity()

        block = Block()
        model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=block)]))
        with tempfile.TemporaryDirectory() as root:
            os.environ["DEEPSEEK_STREAM_ROOT"] = root
            os.environ["DEEPSEEK_MASTER_DIR"] = root
            stream = install_streamed_experts(model)
            master = stream.store.open("layer0e0.w1").master
            self.assertEqual(master.shape, (32, 64))
        self.assertFalse(block.experts.gate_up_proj.requires_grad)
        self.assertFalse(block.experts.down_proj.requires_grad)
        self.assertFalse(block.gate.weight.requires_grad)

    def test_large_decoded_e8m0_is_not_decoded_twice(self):
        values = torch.tensor([[0., .5, 1., 1.5, 2., 3., 4., 6., -1., -4.]])
        packed, _ = pack_mxfp4(values.numpy())
        if hasattr(torch, "float8_e8m0fnu"):
            scales = torch.tensor([133], dtype=torch.uint8).view(torch.float8_e8m0fnu)  # 2**6 = 64
            restored = dequant_fp4(torch.from_numpy(packed), scales, values.shape)
            torch.testing.assert_close(restored, values * 64, rtol=0, atol=0)

    def test_dense_e8m0_bytes_are_power_of_two_scales(self):
        from native_fit import _dequant_dense

        class Native:
            weight = torch.ones(1, 64, dtype=torch.float8_e4m3fn)
            weight_scale_inv = torch.tensor([[127, 128]], dtype=torch.uint8)

        restored = _dequant_dense(Native())
        expected = torch.cat((torch.ones(32), torch.full((32,), 2.))).reshape(1, 64)
        torch.testing.assert_close(restored, expected)

    def test_merge_lora_adds_scaled_ba_to_frozen_weight(self):
        base = torch.nn.Linear(4, 3, bias=False)
        original = base.weight.detach().clone()
        wrapped = LoRALinear(base, rank=2, alpha=4)
        with torch.no_grad():
            wrapped.A.copy_(torch.arange(8.).reshape(2, 4) / 20)
            wrapped.B.copy_(torch.arange(6.).reshape(3, 2) / 30)
        merged = merge_lora(wrapped)
        expected = original + 2 * wrapped.B @ wrapped.A
        self.assertIsInstance(merged, torch.nn.Linear)
        torch.testing.assert_close(merged.weight, expected)

    def test_supervised_example_masks_prompt_and_keeps_eos(self):
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt=False):
                assert tokenize
                ids = []
                for message in messages:
                    ids.extend([{"user": 10, "assistant": 20}[message["role"]], len(message["content"])])
                if add_generation_prompt:
                    ids.append(20)
                return ids

        messages = [
            {"role": "user", "content": "abc"},
            {"role": "assistant", "content": "42"},
        ]
        ids, labels = supervised_example(Tokenizer(), messages, max_tokens=32)
        self.assertEqual(ids, [10, 3, 20, 2, 1])
        self.assertEqual(labels, [-100, -100, -100, 2, 1])

    def test_supervised_example_accepts_transformers_batch_encoding(self):
        class Encoding:
            def __init__(self, ids):
                self.ids = ids

        class BatchTokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt=False):
                assert tokenize
                ids = []
                for message in messages:
                    ids.extend([{"user": 10, "assistant": 20}[message["role"]], len(message["content"])])
                if add_generation_prompt:
                    ids.append(20)
                return {"input_ids": [Encoding(ids)], "attention_mask": [[1] * len(ids)]}

        messages = [
            {"role": "user", "content": "abc"},
            {"role": "assistant", "content": "42"},
        ]
        ids, labels = supervised_example(BatchTokenizer(), messages, max_tokens=32)
        self.assertEqual(ids, [10, 3, 20, 2, 1])
        self.assertEqual(labels, [-100, -100, -100, 2, 1])

    def test_expert_backward_submits_real_gradients_and_streams_one(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = BucketStore(root / "nvme", root / "host")
            stream = ExpertStream(store)
            native = {
                "w1": torch.randn(6, 4) / 20,
                "w3": torch.randn(6, 4) / 20,
                "w2": torch.randn(4, 6) / 20,
            }
            for suffix, value in native.items():
                stream.record(f"e.{suffix}", value.numpy())

            def provider(key):
                self.assertEqual(key, "e")
                return native

            x = torch.randn(2, 4, requires_grad=True)
            route = torch.tensor([[.5], [.25]])
            output = ExpertComputation.apply(x, route, "e", stream, provider)
            self.assertEqual(output.shape, (2, 4))
            output.square().sum().backward()
            self.assertIsNotNone(x.grad)
            for suffix in native:
                self.assertTrue((root / "nvme" / f"e.{suffix}.grad").exists())

            peaks = []

            def publish(key, master, packed):
                peaks.append(len(store.open_cache))
                self.assertEqual(master.shape, tuple(native[key.rsplit(".", 1)[-1]].shape))

            metrics = stream.step(publish=publish)
            self.assertEqual(metrics["buckets"], 3)
            self.assertEqual(max(peaks), 1)


if __name__ == "__main__":
    unittest.main()
