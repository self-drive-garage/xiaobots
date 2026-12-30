"""CPU-only restart checks. No GPUs, private data or model downloads."""

import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if find_spec("torch"):
    import torch
    import torch.distributed as dist
    from rank_state import load_rank, save_rank


class Cursor:
    def __init__(self):
        self.step = 0

    def state_dict(self):
        return {"step": self.step}

    def load_state_dict(self, state):
        self.step = state["step"]


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class RankStateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "rank-0.pt"
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def make_recipe(self, mesh=None):
        model = torch.nn.Module()
        model.frozen = torch.nn.Parameter(torch.zeros(3), requires_grad=False)
        for name in ("lora_A", "lora_B"):
            value = torch.randn(3, 4)
            if mesh is not None:
                from torch.distributed.tensor import distribute_tensor, Replicate, Shard
                value = distribute_tensor(value, mesh, [Replicate(), Shard(0)])
            setattr(model, name, torch.nn.Parameter(value))
        opt = torch.optim.AdamW([model.lora_A, model.lora_B], lr=.01, foreach=False)
        return SimpleNamespace(
            model_parts=[model], optimizer=[opt],
            lr_scheduler=[torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=.8)],
            step_scheduler=Cursor(), dataloader=Cursor(), val_dataloader=Cursor(),
            rng=SimpleNamespace(state_dict=torch.get_rng_state, load_state_dict=torch.set_rng_state),
        )

    def update(self, recipe):
        for p in recipe.optimizer[0].param_groups[0]["params"]:
            p.grad = torch.full_like(p, torch.rand(()).item())
        recipe.optimizer[0].step()
        recipe.optimizer[0].zero_grad(set_to_none=True)
        recipe.lr_scheduler[0].step()
        recipe.step_scheduler.step += 1
        recipe.dataloader.step += 1

    def compare_restart(self, mesh=None):
        original = self.make_recipe(mesh)
        self.update(original)
        original.val_dataloader.step = 11
        save_rank(original, self.path, 0)
        saved = torch.load(self.path, weights_only=True)
        self.assertEqual(set(saved["weights"]), {"lora_A", "lora_B"})
        self.assertTrue(all(type(w) is torch.Tensor for w in saved["weights"].values()))
        self.update(original)
        resumed = self.make_recipe(mesh)
        load_rank(resumed, self.path, 0)
        self.assertEqual(resumed.val_dataloader.step, 11)
        self.update(resumed)
        self.assertEqual(resumed.step_scheduler.step, 2)
        self.assertEqual(resumed.dataloader.step, 2)
        self.assertEqual(original.lr_scheduler[0].state_dict(), resumed.lr_scheduler[0].state_dict())
        for a, b in zip(original.model_parts[0].parameters(), resumed.model_parts[0].parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(original.optimizer[0].state_dict(), resumed.optimizer[0].state_dict(),
                                   rtol=0, atol=0)

    def test_exact_next_update(self):
        self.compare_restart()

    def test_refuse_dropped_moments_and_invalid_shard_shapes(self):
        recipe = self.make_recipe()
        self.update(recipe)
        save_rank(recipe, self.path, 0)
        saved = torch.load(self.path, weights_only=True)
        saved["weights"]["lora_A"] = torch.zeros(1)
        torch.save(saved, self.path)
        with self.assertRaisesRegex(ValueError, "shard"):
            load_rank(recipe, self.path, 0)
        saved["optimizer"]["state"].pop(0)
        torch.save(saved, self.path)
        with self.assertRaisesRegex(ValueError, "AdamW"):
            load_rank(recipe, self.path, 0)

    def test_dtensor_adam_moments(self):
        if not dist.is_available() or not dist.is_gloo_available() or dist.is_initialized():
            self.skipTest("requires an unused Gloo process group")
        dist.init_process_group("gloo", init_method=(self.path.parent / "store").as_uri(), rank=0, world_size=1)
        self.addCleanup(dist.destroy_process_group)
        self.compare_restart(dist.device_mesh.init_device_mesh("cpu", (1, 1)))

    def test_reject_stale_step_rank_world_and_optimizer_order(self):
        recipe = self.make_recipe()
        self.update(recipe)
        save_rank(recipe, self.path, 0)
        with self.assertRaises(ValueError):
            load_rank(recipe, self.path, 1)
        for rank, size in ((0, 2), (1, 2)):
            with patch.object(dist, "is_initialized", return_value=True), \
                    patch.object(dist, "get_rank", return_value=rank), \
                    patch.object(dist, "get_world_size", return_value=size), self.assertRaises(ValueError):
                load_rank(recipe, self.path, 0)
        recipe.optimizer[0].param_groups[0]["params"].reverse()
        with self.assertRaises(ValueError):
            load_rank(recipe, self.path, 0)
