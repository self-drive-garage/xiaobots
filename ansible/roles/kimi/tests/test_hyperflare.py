"""Run the numerical and shard tests with torch and safetensors available."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

ROLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROLE / "files/hyperflare"))


class ProfileTest(unittest.TestCase):
    def test_gpu_only_profile(self):
        (play,) = yaml.safe_load((ROLE.parents[1] / "kimi-hyperflare.yml").read_text())
        self.assertEqual(play["hosts"], "deepseek_nodes")
        self.assertEqual(
            play["vars"], {"kimi_backend": "hyperflare", "kimi_weights": "mxfp4", "kimi_offload_gib": 0}
        )
        cfg = yaml.safe_load((ROLE / "vars/main.yml").read_text())
        dockerfile = (ROLE / "files/hyperflare/Dockerfile").read_text()
        self.assertEqual(dockerfile.splitlines()[0], "FROM " + cfg["kimi_image"])


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "requires PyTorch and safetensors",
)
class HyperflareTest(unittest.TestCase):
    def test_decoder_rejects_missing_or_off_device_weights(self):
        import torch
        from hyperflare_kimi import check_decoder

        model = torch.nn.Linear(2, 2)
        names = {"weight", "bias"}
        check_decoder(model, names, torch.device("cpu"))
        with self.assertRaisesRegex(RuntimeError, "Missing Kimi decoder weight bias"):
            check_decoder(model, {"weight"}, torch.device("cpu"))
        with self.assertRaisesRegex(RuntimeError, "Expected weight on cuda:0"):
            check_decoder(model, names, torch.device("cuda:0"))

    def test_split_and_dense_tensors(self):
        import torch
        from hyperflare_kimi import EMBED, LAYER, STAGES, TAIL, decoder_tensors
        from safetensors.torch import save_file

        self.assertEqual(STAGES, ((0, 47), (47, 93)))
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        names = [f"{LAYER}{i}.self_attn.q_proj.weight" for i in range(93)]
        keys = [
            *names,
            EMBED,
            *TAIL,
            "vision_tower.encoder.weight",
            f"{LAYER}2.block_sparse_moe.shared_experts.up_proj.weight",
            f"{LAYER}47.block_sparse_moe.experts.0.w1.weight_packed",
        ]
        save_file({k: torch.tensor(i) for i, k in enumerate(keys)}, folder / "weights.safetensors")
        manifest = SimpleNamespace(
            snapshot=folder, tensors={k: SimpleNamespace(shard="weights.safetensors") for k in keys}
        )
        first, last = [dict(decoder_tensors(manifest, i)) for i in range(2)]
        self.assertEqual(set(first), {EMBED, *names[:47]})
        self.assertEqual(set(last), TAIL | set(names[47:]))
        self.assertEqual(last[names[47]].item(), 47)

    def test_correction_only_affects_selection(self):
        import torch
        from hyperflare_kimi import select_experts

        scores = torch.tensor([[0.8, 0.2, 0.5]])
        ids, probabilities = select_experts(torch.logit(scores), torch.tensor([0.0, 0.7, 0.0]), 2)
        self.assertEqual(ids.dtype, torch.int32)
        self.assertEqual(ids.tolist(), [[1, 0]])
        torch.testing.assert_close(probabilities, torch.tensor([[0.2, 0.8]]))

    def test_sharded_forward_matches_unsharded_math(self):
        import torch
        from hyperflare_kimi import HyperflareMoE
        from torch.nn.functional import linear, rms_norm

        def situ(value):
            gate, up = value.chunk(2, dim=-1)
            return 4 * (gate / 4).tanh() * gate.sigmoid() * (25 * (up / 25).tanh())

        gen = torch.Generator().manual_seed(19)

        def values(*shape):
            return torch.randn(*shape, generator=gen)

        x, down, gate = values(3, 16), values(8, 16), values(8, 16)
        up, norm, shared, output = values(16, 8), values(8), values(32, 16), values(16, 16)
        scores, latent = linear(x, gate).sigmoid(), linear(x, down)
        weights, ids = scores.topk(2)
        scales = (weights * ids / weights.sum(-1, keepdim=True)).sum(-1, keepdim=True)
        total = latent * scales
        reference = linear(rms_norm(total, (8,), norm, 1e-5), up) + linear(situ(linear(x, shared)), output)
        partials = []
        mm = torch.mm
        for rank in range(8):
            block = HyperflareMoE(1)
            local = iter([latent, linear(x, gate)])

            def gather(value, dim, rank=rank, local=local):
                expected = next(local)
                torch.testing.assert_close(value, expected[:, rank : rank + 1])
                return expected

            def reduce(value):
                if value.shape == total.shape:
                    torch.testing.assert_close(value, total / 8)
                    return total
                partials.append(value)
                return value

            def experts(_, value, ids, weights):
                return value * (ids * weights).sum(-1, keepdim=True) / 8

            def normalize(value, gamma, out, eps, begin):
                out.copy_(rms_norm(value, (8,), eps=eps)[:, begin : begin + 1] * gamma)

            group = SimpleNamespace(all_gather=gather, all_reduce=reduce)
            kernels = SimpleNamespace(rms_norm_columns=normalize, situ=lambda a, b: b.copy_(situ(a)))
            cols = slice(2 * rank, 2 * rank + 2)
            gate_up = torch.cat([shared[cols], shared[16:][cols]])
            block.bind(
                {
                    "latent_down_rows": down[rank : rank + 1],
                    "router": gate[rank : rank + 1],
                    "correction": torch.zeros(8),
                    "experts": None,
                    "latent_norm": norm[rank : rank + 1],
                    "latent_up": up[:, rank : rank + 1],
                    "shared": {"gate_up": gate_up, "down": output[:, cols]},
                },
                experts,
                group,
                kernels,
                rank,
                {"num_experts_per_token": 2, "rms_norm_eps": 1e-5},
            )
            # CPU mm has no CUDA-only out_dtype argument.
            with patch.object(torch, "mm", lambda a, b, out_dtype: mm(a, b).to(out_dtype)):
                block(x)
        torch.testing.assert_close(sum(partials), reference, atol=1e-4, rtol=1e-4)
