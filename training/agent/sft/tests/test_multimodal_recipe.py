"""MarineRecipe against stand-ins, the shipped configuration and the preflight command.

NeMo AutoModel is not installed where these tests run: its four modules are replaced by small stand-ins, and
the process group by threads that meet at a barrier. The tests prove the recipe's own logic (what is compared
across ranks, what each host keeps, which numbers validation reports). They prove nothing about NeMo.
"""

import ast
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import threading
import unittest
import warnings
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from marine_fixture import SAMPLE, TEKKEN, mm, sample_pin

SFT = Path(mm.__file__).parent
CONFIG = SFT / "multimodal.yaml"
needs_torch = unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
needs_yaml = unittest.skipUnless(find_spec("yaml"), "Requires PyYAML")


class World:
    """Stand-in for torch.distributed: every rank is a thread and collectives meet at a barrier."""

    def __init__(self, ranks, per_host):
        self.ranks, self.per_host = ranks, per_host
        self.local = threading.local()
        self.meet = threading.Barrier(ranks, timeout=30)
        self.slots = [None] * ranks

    def is_initialized(self):
        return True

    def get_rank(self):
        return self.local.rank

    def get_world_size(self):
        return self.ranks

    def lead(self):
        return self.local.rank % self.per_host == 0

    def barrier(self):
        self.meet.wait()

    def _exchange(self, tensor, combine):
        self.slots[self.local.rank] = tensor.clone()
        self.meet.wait()
        result = combine(self.slots)
        self.meet.wait()  # Nobody deposits the next value before everybody has read this one.
        tensor.copy_(result)

    def all_reduce(self, tensor):
        self._exchange(tensor, lambda slots: sum(slots))

    def broadcast(self, tensor, src):
        self._exchange(tensor, lambda slots: slots[src])

    def run(self, work):
        """Call work(rank) on one thread per rank. Returns each rank's result, or the error it raised."""
        results = [None] * self.ranks

        def target(rank):
            self.local.rank = rank
            try:
                results[rank] = work(rank)
            except Exception as error:  # Reported per rank; the test decides what was expected.
                results[rank] = error
                if not isinstance(error, ValueError):
                    self.meet.abort()

        threads = [threading.Thread(target=target, args=(rank,)) for rank in range(self.ranks)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.meet.reset()
        return results


class Scheduler:
    """NeMo checkpoints inside the yielded step: its saved cursor already names the next one."""

    def __init__(self):
        self.step = self.epoch = 0

    def state_dict(self):
        return {"step": self.step + 1}

    def load_state_dict(self, state):
        self.step = state["step"]


class Loader(list):
    def __init__(self, dataset, batches=()):
        super().__init__(batches)
        self.dataset, self.cursor = dataset, 0

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        self.cursor = state["cursor"]


def dataset(rows=4, ranks=1, pin="a" * 64, order="length", mark="order-1"):
    return SimpleNamespace(pin=pin, ranks=ranks, order=order, rows=list(range(rows)), fingerprint=lambda: mark)


@needs_torch
class RecipeTest(unittest.TestCase):
    def setUp(self):
        import torch

        class Parent:
            def log_val_metrics(self, log_data):
                self.metric_logger_valid.log(log_data)

            def _run_train_optim_step(self, batches, max_grad_norm=None):
                return self.loss_fn.global_rows

            def _run_validation_loader(self, *, step=None):
                sample = self._run_validation_epoch(self.val_dataloader)
                sample.step = sample.step if step is None else step
                self.log_val_metrics(sample)
                return {"val_loss": sample.metrics["val_loss"]}

            def run_train_validation_loop(self):
                return "trained"

        stubs = {
            "nemo_automodel.components.loggers.metric_logger": SimpleNamespace(MetricsSample=SimpleNamespace),
            "nemo_automodel.components.loss.masked_ce": SimpleNamespace(MaskedCrossEntropy=torch.nn.Module),
            "nemo_automodel.components.training.batch": SimpleNamespace(move_batch_to_device=lambda b, device: b),
            "nemo_automodel.recipes.vlm.finetune": SimpleNamespace(FinetuneRecipeForVLM=Parent),
        }
        spec = spec_from_file_location("marine_recipe_under_test", SFT / "multimodal_recipe.py")
        self.recipe = module_from_spec(spec)
        with patch.dict(sys.modules, stubs):
            spec.loader.exec_module(self.recipe)
        import rank_state

        self.rank_state = rank_state
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.hosts = [Path(folder.name) / name for name in ("host-a", "host-b")]
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        start = patch.dict(os.environ, {"LOCAL_RANK": "0"})
        start.start()
        self.addCleanup(start.stop)
        os.environ.pop("MARINE_START", None)

    def model(self, seed=0):
        import torch

        torch.manual_seed(seed)

        class Flash(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.vision_tower = torch.nn.Linear(2, 2).requires_grad_(False)
                self.model.multi_modal_projector = torch.nn.Linear(2, 2).requires_grad_(False)
                self.embed = torch.nn.Embedding(16, 8).requires_grad_(False)
                self.drop = torch.nn.Dropout(0.5)
                self.lora = torch.nn.Linear(8, 16)

            def forward(self, input_ids, attention_mask=None):
                self.modes = (self.training, self.drop.training)
                return self.lora(self.drop(self.embed(input_ids)))

        return Flash()

    def run_on(self, folder, rank=0, seed=0, **data):
        """One rank's recipe object with everything the hooks read from NeMo."""
        import torch

        recipe = self.recipe
        run = recipe.MarineRecipe()
        model = self.model(seed)
        run.model_parts, run.peft_config = [model], object()
        run.optimizer = [torch.optim.AdamW(model.lora.parameters(), lr=0.01, foreach=False)]
        run.lr_scheduler = [torch.optim.lr_scheduler.StepLR(run.optimizer[0], step_size=1, gamma=0.5)]
        run.step_scheduler = Scheduler()
        run.dataloader, run.val_dataloader = Loader(dataset(**data)), Loader(dataset(**data))
        run.rng = SimpleNamespace(state_dict=torch.get_rng_state, load_state_dict=torch.set_rng_state)
        run.dist_env = SimpleNamespace(device="cpu")
        run.loss_fn = recipe.ConversationLoss()
        run.metric_logger_train, run.metric_logger_valid = Mock(), Mock()
        run.cfg = {"distributed.multimodal.frozen_sharding": "root", "distributed.moe.wrap_outer_model": True}
        run.pp_enabled, run.pack_size, run.mesh_context = False, 0, SimpleNamespace(cp_size=1)

        def save_model(parts, path, peft_config):
            # Stand-in for NeMo's adapter export, which rank 0 writes.
            if rank == 0 and getattr(run, "exports", True):
                (Path(path) / "model").mkdir()
                for name in recipe.ADAPTER:
                    (Path(path) / "model" / name).write_text("adapter")

        run.checkpointer = SimpleNamespace(config=SimpleNamespace(checkpoint_dir=str(folder)),
                                           save_model=save_model, async_wait=lambda: None)
        return run

    def update(self, run):
        """One optimizer update, so that AdamW has moments to save."""
        import torch

        for param in run.model_parts[0].lora.parameters():
            param.grad = torch.full_like(param, torch.rand(()).item())
        run.optimizer[0].step()
        run.optimizer[0].zero_grad(set_to_none=True)
        run.lr_scheduler[0].step()

    def world(self, ranks=4, per_host=2):
        """A run of `ranks` threads on two hosts with separate folders. Returns (world, recipe objects)."""
        world = World(ranks, per_host)
        for target in (self.recipe, self.rank_state):
            swap = patch.object(target, "dist", world)
            swap.start()
            self.addCleanup(swap.stop)
        lead = patch.object(self.recipe, "host_lead", world.lead)
        lead.start()
        self.addCleanup(lead.stop)
        return world, [self.run_on(self.hosts[rank // per_host], rank, seed=rank, ranks=ranks) for rank in range(ranks)]

    def assert_all_raise(self, results, pattern):
        for result in results:
            self.assertIsInstance(result, ValueError, result)
            self.assertRegex(str(result), pattern)

    def test_collectives_outside_a_distributed_run(self):
        recipe = self.recipe
        self.assertEqual(recipe.world(), (0, 1))
        self.assertTrue(recipe.host_lead())
        self.assertEqual(recipe.world_sum([1, 2.5]).tolist(), [1, 2.5])
        self.assertEqual(recipe.from_first_rank([3, 4]), [3, 4])
        self.assertTrue(recipe.same_everywhere("pin"))
        recipe.barrier()
        recipe.fail_everywhere(False, "no")
        with self.assertRaisesRegex(ValueError, "stop"):
            recipe.fail_everywhere(True, "stop")
        with patch.dict(os.environ, {"LOCAL_RANK": "3"}):
            self.assertFalse(recipe.host_lead())

    def test_collectives_on_a_real_process_group(self):
        import torch.distributed as dist

        try:
            dist.init_process_group("gloo", init_method=(self.hosts[0].parent / "store").as_uri(), rank=0,
                                    world_size=1)
        except (RuntimeError, OSError) as error:
            if isinstance(error, PermissionError) or "Cannot resolve 127.0.0.1" in str(error):
                self.skipTest(f"No loopback socket in this sandbox: {error}")
            raise
        self.addCleanup(dist.destroy_process_group)
        recipe = self.recipe
        self.assertEqual(recipe.world(), (0, 1))
        self.assertEqual(recipe.world_sum([1, 2.5]).tolist(), [1, 2.5])
        self.assertEqual(recipe.from_first_rank([3, 4]), [3, 4])
        self.assertTrue(recipe.same_everywhere("pin"))
        recipe.barrier()
        with self.assertRaisesRegex(ValueError, "stop"):
            recipe.fail_everywhere(True, "stop")

    def test_ranks_compare_the_release_without_a_shared_folder(self):
        world, runs = self.world()
        self.assertEqual(world.run(lambda rank: self.recipe.world_sum([rank, 1]).tolist()), [[6, 4]] * 4)
        self.assertEqual(world.run(lambda rank: self.recipe.from_first_rank([rank + 7])), [[7]] * 4)
        self.assertEqual(world.run(lambda rank: self.recipe.same_everywhere("pin")), [True] * 4)
        self.assertEqual(world.run(lambda rank: self.recipe.same_everywhere("pin" + "x" * (rank == 2))), [False] * 4)
        # A fresh start: each rank looks only at its own host's folder, which NeMo's empty logs may already hold.
        self.hosts[1].mkdir()
        (self.hosts[1] / "training.jsonl").touch()
        self.assertEqual(world.run(lambda rank: runs[rank].load_checkpoint()), [None] * 4)
        self.assertEqual(world.run(lambda rank: runs[rank]._check_release()), [None] * 4)
        records = [json.loads((host / "marine-run.json").read_text()) for host in self.hosts]
        self.assertEqual(records[0], records[1])
        self.assertEqual(records[0], {"pin": "a" * 64, "ranks": 4, "train": "order-1", "validation": "order-1"})
        self.assertEqual(sorted(p.name for p in self.hosts[0].iterdir()), ["marine-run.json"])
        self.assertEqual(sorted(p.name for p in self.hosts[1].iterdir()), ["marine-run.json", "training.jsonl"])
        # The folder is no longer new: a second fresh start is refused on every rank, also on the other host.
        (self.hosts[0] / "marine-run.json").unlink()
        self.assert_all_raise(world.run(lambda rank: runs[rank].load_checkpoint()), "new, empty checkpoint folder")
        for name, value in (("pin", "b" * 64), ("fingerprint", lambda: "order-2"), ("ranks", 2)):
            # One rank with another release, another row order or another rank count stops all of them.
            original = getattr(runs[3].dataloader.dataset, name)
            setattr(runs[3].dataloader.dataset, name, value)
            self.assert_all_raise(world.run(lambda rank: runs[rank]._check_release()), "same release pin, row order")
            setattr(runs[3].dataloader.dataset, name, original)
        runs[1].val_dataloader.dataset.pin = "c" * 64
        self.assert_all_raise(world.run(lambda rank: runs[rank]._check_release()), "same release pin")
        with self.assertRaisesRegex(ValueError, "starts a new run, or resumes"):
            runs[0].load_checkpoint("LATEST")
        with patch.dict(os.environ, {"MARINE_START": "continue"}):
            self.assert_all_raise(world.run(lambda rank: runs[rank].load_checkpoint()), "MARINE_START must be")

    def batches(self):
        """Validation rows on two ranks: all three tracks, mixed lengths and one masked padding row."""
        samples = [{"input_ids": [1, 2, 3, 4], "labels": [-100, 3, 4, 5], "pixel_values": [], "track": 0},
                   {"input_ids": [5, 6], "labels": [-100, 7], "pixel_values": [], "track": 1},
                   {"input_ids": [7, 8, 9], "labels": [-100, -100, 1], "pixel_values": [], "track": 2},
                   {"input_ids": [9, 3, 1, 2, 6], "labels": [-100, 2, 3, 4, 5], "pixel_values": [], "track": 0},
                   {"input_ids": [5, 6], "labels": [-100, -100], "pixel_values": [], "track": 1}]
        split = [[mm.collate(samples[0:2], tracks=True), mm.collate(samples[2:3], tracks=True)],
                 [mm.collate(samples[3:4], tracks=True), mm.collate(samples[4:5], tracks=True)]]
        return samples, split

    def test_validation_reports_both_means_per_track_and_restores_the_modes(self):
        import torch

        samples, split = self.batches()
        world, runs = self.world(ranks=2, per_host=1)
        for run in runs:
            run.model_parts[0].load_state_dict(runs[0].model_parts[0].state_dict())
            run.model_parts[0].model.vision_tower.eval()  # A frozen part that was in evaluation mode stays there.
            run.step_scheduler.step, run.step_scheduler.epoch = 7, 1
        loaders = [Loader(dataset(rows=4, ranks=2), split[rank]) for rank in range(2)]
        results = world.run(lambda rank: runs[rank]._run_validation_epoch(loaders[rank]))
        first, second = results
        self.assertEqual(first.metrics, second.metrics)
        self.assertEqual((first.step, first.epoch), (7, 1))
        for run in runs:
            model = run.model_parts[0]
            self.assertEqual(model.modes, (False, False))  # The forward ran in evaluation mode.
            self.assertTrue(model.training and model.drop.training and model.lora.training)
            self.assertFalse(model.model.vision_tower.training)
            self.assertEqual(run.validated, (7, first.metrics["val_loss"]))
        # Reference: every real row on its own, in evaluation mode, with plain loops.
        model = runs[0].model_parts[0].eval()
        per_track = {name: [] for name in mm.TRACKS}
        for sample in samples[:4]:
            logp = torch.log_softmax(model(torch.tensor([sample["input_ids"]]))[0].double(), dim=-1)
            losses = [-logp[i, y].item() for i, y in enumerate(sample["labels"]) if y != -100]
            per_track[mm.TRACKS[sample["track"]]].append(losses)
        model.train()
        everything = [losses for rows in per_track.values() for losses in rows]
        metrics = first.metrics
        self.assertAlmostEqual(metrics["val_loss"], sum(sum(x) / len(x) for x in everything) / 4, places=5)
        self.assertAlmostEqual(metrics["val_loss_token"], sum(map(sum, everything)) / 9, places=5)
        self.assertEqual((metrics["conversations"], metrics["num_label_tokens"]), (4, 9))
        for name, rows in per_track.items():
            self.assertEqual(metrics[f"conversations_{name}"], len(rows))
            self.assertEqual(metrics[f"num_label_tokens_{name}"], sum(map(len, rows)))
            self.assertAlmostEqual(metrics[f"val_loss_{name}"], sum(sum(x) / len(x) for x in rows) / len(rows), places=5)
            self.assertAlmostEqual(metrics[f"val_loss_token_{name}"], sum(map(sum, rows)) / sum(map(len, rows)), places=5)
        self.assertNotAlmostEqual(metrics["val_loss"], metrics["val_loss_token"], places=3)
        self.assertEqual((metrics["lr"], metrics["mem"]), (0.01, 0))
        # A model that was not training is not switched to training either.
        for run in runs:
            run.model_parts[0].eval()
        world.run(lambda rank: runs[rank]._run_validation_epoch(loaders[rank]))
        self.assertFalse(any(module.training for run in runs for module in run.model_parts[0].modules()))
        # A row that no rank saw, a batch without tracks and a loss that is not finite stop every rank.
        runs[0].model_parts[0].train()
        loaders[0].dataset.rows = loaders[1].dataset.rows = list(range(5))
        self.assert_all_raise(world.run(lambda rank: runs[rank]._run_validation_epoch(loaders[rank])), "Incomplete")
        self.assertTrue(runs[0].model_parts[0].training)
        with self.assertRaisesRegex(ValueError, "tracks: true"):
            runs[0]._run_validation_epoch(Loader(dataset(), [mm.collate(samples[:1])]))
        self.assertTrue(runs[0].model_parts[0].drop.training)
        loaders[0].dataset.rows = loaders[1].dataset.rows = list(range(4))
        with torch.no_grad():
            runs[1].model_parts[0].lora.bias.fill_(math.nan)
        self.assert_all_raise(world.run(lambda rank: runs[rank]._run_validation_epoch(loaders[rank])), "nonfinite")

    def test_training_step_counts_rows_of_the_whole_update(self):
        import torch

        world, runs = self.world(ranks=2, per_host=1)
        real, padding = torch.tensor([[-100, 1, 0]]), torch.tensor([[-100, -100, -100]])
        batches = [[{"labels": real}, {"labels": real}], [{"labels": real}, {"labels": padding}]]
        self.assertEqual(world.run(lambda rank: runs[rank]._run_train_optim_step(batches[rank], 1.0)), [3, 3])
        self.assertEqual([run.loss_fn.global_rows for run in runs], [None, None])
        logits = torch.zeros(1, 3, 2)
        with self.assertRaisesRegex(ValueError, "needs MarineRecipe"):
            runs[0].loss_fn(logits, real, num_label_tokens=2)
        runs[0].loss_fn.global_rows = 3
        self.assertAlmostEqual(runs[0].loss_fn(logits, real, num_label_tokens=87).item(), math.log(2) / 3, places=6)
        self.assertEqual(runs[0].loss_fn(logits, padding).item(), 0)
        runs[0].loss_fn.global_rows = None
        # In length order every rank of an update has one shape. Another shape means that the loader does
        # not deal the dataset's blocks: every rank stops at that update.
        batches[1][1] = {"labels": torch.tensor([[-100, 1]])}
        self.assert_all_raise(world.run(lambda rank: runs[rank]._run_train_optim_step(batches[rank])),
                              "batches of different length")
        self.assertEqual([run.loss_fn.global_rows for run in runs], [None, None])
        for run in runs:
            run.dataloader.dataset.order = "file"
        self.assertEqual(world.run(lambda rank: runs[rank]._run_train_optim_step(batches[rank])), [4, 4])

    def checkpoint(self, world, runs, step, loss, epoch=0):
        def work(rank):
            run = runs[rank]
            self.update(run)
            run.step_scheduler.step, run.step_scheduler.epoch = step, epoch
            run.validated = (step, loss)
            run.save_checkpoint(epoch, step, 0.5, {"val_loss": loss})

        return world.run(work)

    def folders(self, host):
        return sorted(path.name for path in host.iterdir() if path.is_dir())

    def test_each_host_keeps_the_latest_and_the_lowest_validation_loss(self):
        world, runs = self.world()
        world.run(lambda rank: runs[rank].load_checkpoint())
        (self.hosts[0] / "training.jsonl").write_text('{"step": 0}\n')
        (self.hosts[0] / "validation.jsonl").write_text('{"step": -1}\n')
        expected = [(4, 0.9, ["epoch_0_step_4"], 4), (9, 0.7, ["epoch_0_step_9"], 9),
                    (14, 0.7, ["epoch_0_step_14", "epoch_0_step_9"], 9),  # The earliest of equal losses stays.
                    (19, 0.8, ["epoch_0_step_19", "epoch_0_step_9"], 9),
                    (24, 0.6, ["epoch_1_step_24"], 24)]
        for step, loss, kept, best in expected:
            epoch = step // 20
            self.assertEqual(self.checkpoint(world, runs, step, loss, epoch), [None] * 4)
            for host in self.hosts:
                self.assertEqual(self.folders(host), kept)
                retained = json.loads((host / "retained.json").read_text())
                self.assertEqual((retained["latest"], retained["best"]["step"]),
                                 ({"epoch": epoch, "step": step, "val_loss": loss}, best))
            self.assertEqual([run.retained for run in runs], [retained] * 4)
            self.assertEqual([run.validated for run in runs], [None] * 4)
        # Each rank's restart state is on its own host; the adapter and the logs are where rank 0 runs.
        latest = "epoch_1_step_24"
        self.assertEqual(sorted(p.name for p in (self.hosts[0] / latest).iterdir()),
                         ["model", "rank_0.pt", "rank_1.pt", "training.jsonl", "validation.jsonl"])
        self.assertEqual(sorted(p.name for p in (self.hosts[1] / latest).iterdir()), ["rank_2.pt", "rank_3.pt"])
        self.assertEqual((self.hosts[0] / latest / "validation.jsonl").read_text(), '{"step": -1}\n')
        self.assertEqual(sorted(p.name for p in self.hosts[1].iterdir()), [latest, "retained.json"])
        # No checkpoint without a validation at the same update.
        for stale in (None, (28, 0.5)):
            def work(rank, stale=stale):
                runs[rank].step_scheduler.step, runs[rank].validated = 29, stale
                runs[rank].save_checkpoint(1, 29, 0.5)

            self.assert_all_raise(world.run(work), "needs a validation at the same update")
        self.assertEqual(self.folders(self.hosts[0]), [latest])
        # An export that NeMo did not write stops every rank, and the published pair stays as it was.
        runs[0].exports = False
        self.assert_all_raise(self.checkpoint(world, runs, 29, 0.1, 1), "wrote no adapter")
        for host in self.hosts:
            self.assertEqual(json.loads((host / "retained.json").read_text())["latest"]["step"], 24)
        # Only this recipe's step folders are ever deleted.
        self.recipe.prune(self.hosts[1], {"latest": {"epoch": 1, "step": 24}, "best": {"epoch": 1, "step": 24}})
        self.assertEqual(self.folders(self.hosts[1]), [latest])
        (self.hosts[1] / "notes").mkdir()
        (self.hosts[1] / "epoch_x_step_1").mkdir()
        self.recipe.prune(self.hosts[1], {"latest": {"epoch": 9, "step": 9}, "best": {"epoch": 9, "step": 9}})
        self.assertEqual(self.folders(self.hosts[1]), ["epoch_x_step_1", "notes"])

    def test_resume_restores_every_rank_on_its_own_host(self):
        import torch

        world, runs = self.world()
        world.run(lambda rank: runs[rank].load_checkpoint())
        world.run(lambda rank: runs[rank]._check_release())
        (self.hosts[0] / "validation.jsonl").write_text('{"step": 4}\n')
        self.assertEqual(self.checkpoint(world, runs, 4, 0.9), [None] * 4)
        self.assertEqual(self.checkpoint(world, runs, 9, 0.95), [None] * 4)
        saved = [{name: value.clone() for name, value in run.model_parts[0].state_dict().items()} for run in runs]
        # Work after the last checkpoint: a log line and a folder of a save that was interrupted.
        (self.hosts[0] / "validation.jsonl").write_text('{"step": 4}\n{"step": 14}\n')
        (self.hosts[1] / "epoch_0_step_14").mkdir()
        again = [self.run_on(self.hosts[rank // 2], rank, seed=10 + rank, ranks=4) for rank in range(4)]
        for run in again:
            self.update(run)  # The restored optimizer must have the moments of the saved one.
        self.assertFalse(torch.equal(again[0].model_parts[0].lora.weight, saved[0]["lora.weight"]))
        with patch.dict(os.environ, {"MARINE_START": "resume"}):
            self.assertEqual(world.run(lambda rank: again[rank].load_checkpoint()), [None] * 4)
        for rank, run in enumerate(again):
            self.assertTrue(torch.equal(run.model_parts[0].lora.weight, saved[rank]["lora.weight"]))
            self.assertEqual(run.step_scheduler.step, 10)
            self.assertEqual(run.retained, {"latest": {"epoch": 0, "step": 9, "val_loss": 0.95},
                                            "best": {"epoch": 0, "step": 4, "val_loss": 0.9}})
        self.assertEqual(self.folders(self.hosts[1]), ["epoch_0_step_4", "epoch_0_step_9"])
        self.assertEqual((self.hosts[0] / "validation.jsonl").read_text(), '{"step": 4}\n')
        # The resumed run must be the run that wrote the folders.
        self.assertEqual(world.run(lambda rank: again[rank]._check_release()), [None] * 4)
        for run in again:
            run.dataloader.dataset.pin = run.val_dataloader.dataset.pin = "b" * 64
        self.assert_all_raise(world.run(lambda rank: again[rank]._check_release()), "belongs to another release")
        # The next checkpoint continues the selection: 0.9 after update 5 is still the lowest.
        for run in again:
            run.dataloader.dataset.pin = run.val_dataloader.dataset.pin = "a" * 64
        self.assertEqual(self.checkpoint(world, again, 14, 0.92), [None] * 4)
        self.assertEqual(self.folders(self.hosts[0]), ["epoch_0_step_14", "epoch_0_step_4"])
        # Without rank 0's record nothing resumes, on any rank.
        (self.hosts[0] / "retained.json").unlink()
        with patch.dict(os.environ, {"MARINE_START": "resume"}):
            self.assert_all_raise(world.run(lambda rank: again[rank].load_checkpoint()), "no retained checkpoint")

    def test_a_resume_that_cannot_work_stops_every_rank(self):
        import shutil

        world, runs = self.world()
        world.run(lambda rank: runs[rank].load_checkpoint())
        world.run(lambda rank: runs[rank]._check_release())
        self.assertEqual(self.checkpoint(world, runs, 4, 0.9), [None] * 4)
        self.assertEqual(self.checkpoint(world, runs, 9, 0.95), [None] * 4)

        def resume():
            again = [self.run_on(self.hosts[rank // 2], rank, seed=10 + rank, ranks=4) for rank in range(4)]
            for run in again:
                self.update(run)
            with patch.dict(os.environ, {"MARINE_START": "resume"}):
                return world.run(lambda rank: again[rank].load_checkpoint())

        self.assertEqual(resume(), [None] * 4)
        # A record that save_checkpoint cannot have written: no rank resumes and none waits for rank 0.
        record = self.hosts[0] / "retained.json"
        good = record.read_text()
        for text in (good.replace("0.95", "null"), good.replace("0.95", '"0.95"'), good.replace("0.95", "NaN"),
                     good.replace('"step": 9', '"step": 9.5'), good.replace('"step": 9', '"step": -9'),
                     good.replace('"step": 9', '"step": true'), good.replace('"epoch": 0', '"epoch": "0"'),
                     "[1]", "", '{"latest": [0, 9, 0.95], "best": [0, 4, 0.9]}', '{"latest": {"epoch": 0, "step": 9}}'):
            with self.subTest(record=text):
                self.assertNotEqual(text, good)
                record.write_text(text)
                self.assert_all_raise(resume(), "no retained checkpoint")
        record.write_text(good)
        # A different release or a damaged best step must not lose logs or a newer checkpoint.
        newer = self.hosts[1] / "epoch_0_step_14"
        newer.mkdir()
        marker = self.hosts[1] / "marine-run.json"
        original = marker.read_text()
        marker.write_text("{}")
        with patch.object(self.rank_state, "load_rank") as restore:
            self.assert_all_raise(resume(), "belongs to another release")
            restore.assert_not_called()
        self.assertTrue(newer.exists())
        marker.write_text(original)
        best_state = self.hosts[1] / "epoch_0_step_4" / "rank_3.pt"
        best_state.rename(best_state.with_suffix(".saved"))
        self.assert_all_raise(resume(), "no restart state in epoch_0_step_4")
        best_state.with_suffix(".saved").rename(best_state)
        record.write_text(good.replace("0.95", "0.85"))
        self.assert_all_raise(resume(), "Inconsistent latest and best")
        record.write_text(good)
        self.assertTrue(newer.is_dir())
        newer.rmdir()
        # The other host lost the latest folder: every rank stops before anything is deleted or restored.
        latest, aside = self.hosts[1] / "epoch_0_step_9", self.hosts[1] / "aside"
        shutil.move(latest, aside)
        (self.hosts[1] / "epoch_0_step_14").mkdir()
        self.assert_all_raise(resume(), "no restart state in epoch_0_step_9 on its host")
        self.assertEqual(self.folders(self.hosts[1]), ["aside", "epoch_0_step_14", "epoch_0_step_4"])
        self.assertEqual(self.folders(self.hosts[0]), ["epoch_0_step_4", "epoch_0_step_9"])
        (self.hosts[1] / "epoch_0_step_14").rmdir()
        shutil.move(aside, latest)
        # One rank's file is missing, a link, cut short or that of another rank.
        state = latest / "rank_3.pt"
        saved = state.read_bytes()
        state.unlink()
        self.assert_all_raise(resume(), "no restart state")
        state.symlink_to(latest / "rank_2.pt")
        self.assert_all_raise(resume(), "no restart state")
        state.unlink()
        newer.mkdir()
        for content, reason in ((saved[:len(saved) // 2], "Rank 3 cannot restore rank_3.pt"),
                                ((latest / "rank_2.pt").read_bytes(), "Rank 3 cannot restore rank_3.pt: Wrong rank")):
            state.write_bytes(content)
            with self.assertLogs(level="ERROR") as logs:
                self.assert_all_raise(resume(), "could not restore its state")
            self.assertEqual(len(logs.output), 1)
            self.assertIn(reason, logs.output[0])
            self.assertTrue(newer.is_dir())
        state.write_bytes(saved)
        self.assertEqual(resume(), [None] * 4)
        self.assertFalse(newer.exists())

    def test_ranks_started_in_different_modes_stop_together(self):
        world, runs = self.world()
        world.run(lambda rank: runs[rank].load_checkpoint())
        world.run(lambda rank: runs[rank]._check_release())
        self.assertEqual(self.checkpoint(world, runs, 4, 0.9), [None] * 4)
        before = [sorted(path.name for path in host.rglob("*")) for host in self.hosts]

        class PerRank:
            """The os module with one MARINE_START per rank, as when one host was launched without it."""

            def __init__(self, modes):
                self.modes = modes

            @property
            def environ(self):
                mode = self.modes[world.local.rank]
                return dict(os.environ, **({"MARINE_START": mode} if mode else {}))

            def __getattr__(self, name):
                return getattr(os, name)

        for modes in (("resume", "resume", None, None), (None, None, "resume", "resume"),
                      ("fresh", "resume", "resume", "resume"), ("resume", "resume", "resume", "continue")):
            with self.subTest(modes=modes):
                again = [self.run_on(self.hosts[rank // 2], rank, seed=10 + rank, ranks=4) for rank in range(4)]
                for run in again:
                    self.update(run)
                with patch.object(self.recipe, "os", PerRank(modes)):
                    self.assert_all_raise(world.run(lambda rank: again[rank].load_checkpoint()), "the same on every rank")
                self.assertEqual([sorted(path.name for path in host.rglob("*")) for host in self.hosts], before)
        with patch.object(self.recipe, "os", PerRank(["resume"] * 4)):
            self.assertEqual(world.run(lambda rank: again[rank].load_checkpoint()), [None] * 4)

    def test_baseline_precedes_training_and_unsupported_setups_stop(self):
        samples, split = self.batches()
        self.hosts[0].mkdir()
        run = self.run_on(self.hosts[0])
        run.val_dataloader = Loader(dataset(rows=4), split[0] + split[1])
        run.load_checkpoint()
        self.assertEqual(run.run_train_validation_loop(), "trained")
        baseline, = [call.args[0] for call in run.metric_logger_valid.log.call_args_list]
        self.assertEqual((baseline.step, baseline.metrics["conversations"]), (-1, 4))
        run.metric_logger_valid.flush.assert_called_once()
        run.metric_logger_train.flush.assert_called_once()
        self.assertIsNone(run.validated)  # The baseline is never a checkpoint.
        self.assertTrue((self.hosts[0] / "marine-run.json").is_file())
        with self.assertRaisesRegex(ValueError, "another release, order or run"):
            run.run_train_validation_loop()  # A fresh run never adopts a folder that already has a record.
        (self.hosts[0] / "marine-run.json").unlink()
        run.step_scheduler.step = 5
        run.run_train_validation_loop()
        self.assertEqual(run.metric_logger_valid.log.call_count, 1)
        for change in ({"pp_enabled": True}, {"pack_size": 4096}, {"mesh_context": SimpleNamespace(cp_size=2)},
                       {"loss_fn": object()}):
            other = self.run_on(self.hosts[0])
            vars(other).update(change)
            with self.assertRaisesRegex(ValueError, "unpacked rows, CP=PP=1 and ConversationLoss"):
                other.run_train_validation_loop()
        other = self.run_on(self.hosts[0])
        other.cfg["distributed.multimodal.frozen_sharding"] = "per_layer"
        with self.assertRaisesRegex(ValueError, "outer FSDP root"):
            other.run_train_validation_loop()
        other = self.run_on(self.hosts[0])
        other.model_parts[0].model.vision_tower.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "fully frozen vision_tower"):
            other.run_train_validation_loop()


@needs_yaml
class ConfigTest(unittest.TestCase):
    def setUp(self):
        import yaml

        self.text = CONFIG.read_text(encoding="utf-8")
        self.cfg = yaml.safe_load(self.text)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def comment_above(self, key):
        """The comment lines directly above a key of the configuration."""
        lines = self.text.splitlines()
        index = next(i for i, line in enumerate(lines) if line.strip().startswith(key + ":"))
        above = []
        while lines[index - 1].strip().startswith("#"):
            index -= 1
            above.insert(0, lines[index])
        return " ".join(above)

    def test_starting_values_against_overfitting(self):
        cfg = self.cfg
        steps, lora = cfg["step_scheduler"], cfg["peft"]
        self.assertLessEqual(lora["dim"], 32)
        self.assertEqual(lora["alpha"], 2 * lora["dim"])
        self.assertTrue(1e-5 <= cfg["optimizer"]["lr"] <= 5e-5)
        self.assertEqual(cfg["lr_scheduler"]["lr_decay_style"], "cosine")
        self.assertGreater(cfg["lr_scheduler"]["lr_warmup_steps"], 0)
        self.assertIn(steps["num_epochs"], (1, 2))
        self.assertEqual(steps["val_every_steps"], steps["ckpt_every_steps"])
        self.assertTrue(steps["validate_on_checkpoint"] and steps["save_checkpoint_every_epoch"])
        self.assertEqual(cfg["recipe"], "multimodal_recipe.MarineRecipe")
        self.assertEqual(cfg["loss_fn"]["_target_"], "multimodal_recipe.ConversationLoss")
        self.assertEqual((cfg["dataset"]["order"], cfg["dataloader"]["collate_fn"]["pad_to"]), ("length", "block"))
        for key in ("num_epochs", "ckpt_every_steps", "dim", "alpha", "lr", "lr_decay_style", "lr_warmup_steps"):
            self.assertIn("Starting point", self.comment_above(key), key)
        self.assertIn("not results", self.text)
        # The release pin is not a value to ship: the operator sets the reviewed one.
        with self.assertRaisesRegex(mm.data.DataError, "expected_sha256 must be the SHA-256"):
            mm.load_rows(**{k: v for k, v in cfg["dataset"].items() if k != "_target_"})

    def test_no_hyperparameter_is_pinned_in_the_recipe(self):
        source = (SFT / "multimodal_recipe.py").read_text(encoding="utf-8")
        for word in ("alpha", "dim=", "num_epochs", "every_steps", "warmup", "decay", "max_norm", "weight_decay"):
            self.assertNotIn(word, source)
        numbers = {node.value for node in ast.walk(ast.parse(source))
                   if isinstance(node, ast.Constant) and type(node.value) in (int, float)}
        # Ranks, the six numbers of a retained pair, the four columns of the track totals, bytes per gibibyte.
        self.assertLessEqual(numbers, {0, 1, 3, 4, 6, 1024}, numbers)

    def options(self, cfg):
        return {split: {k: v for k, v in cfg[key].items() if k != "_target_"}
                for split, key in (("train", "dataset"), ("validation", "validation_dataset"))}

    def test_configuration_rules(self):
        import copy

        self.assertEqual(mm._config_problems(self.cfg, self.options(self.cfg)), [])
        changes = [
            (("dataloader", "shuffle"), True, "shuffle must be false for order length"),
            (("dataloader", "drop_last"), True, "train: drop_last must be false"),
            (("validation_dataloader", "drop_last"), True, "validation: drop_last must be false"),
            (("dataloader", "collate_fn", "pad_to"), None, "pad_to: block or a number"),
            (("dataset", "global_batch_size"), 32, "must equal step_scheduler.global_batch_size"),
            (("validation_dataloader", "collate_fn", "tracks"), False, "tracks: true"),
            (("validation_dataloader", "shuffle"), True, "validation_dataloader.shuffle"),
            (("validation_dataset", "max_positions"), 2048, "disagree on max_positions"),
            (("validation_dataset", "split"), "test", "validation: the dataset must be multimodal.load_rows"),
            (("dataloader", "collate_fn", "_target_"), "other.collate", "must collate with multimodal.collate"),
            (("step_scheduler", "ckpt_every_steps"), 50, "equal val_every_steps and ckpt_every_steps"),
            (("step_scheduler", "validate_on_checkpoint"), False, "validate_on_checkpoint"),
            (("step_scheduler", "save_checkpoint_every_epoch"), False, "save_checkpoint_every_epoch"),
            (("step_scheduler", "num_epochs"), 0, "num_epochs"),
            (("step_scheduler", "global_batch_size"), 24, "multiple of 16 ranks times local_batch_size 1"),
            (("distributed", "cp_size"), 2, "cp_size and pp_size of 1"),
            (("distributed", "multimodal", "frozen_sharding"), "per_layer", "frozen_sharding must be root"),
            (("model", "build_vision_tower"), False, "build_vision_tower must be true"),
        ]
        for keys, value, pattern in changes:
            cfg = copy.deepcopy(self.cfg)
            target = cfg
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
            problems = mm._config_problems(cfg, self.options(cfg))
            self.assertTrue(any(pattern in problem for problem in problems), (keys, problems))
        # Static padding and the release's own order remain possible.
        cfg = copy.deepcopy(self.cfg)
        cfg["dataloader"]["collate_fn"]["pad_to"] = 4096
        self.assertEqual(mm._config_problems(cfg, self.options(cfg)), [])
        for key in ("order", "global_batch_size", "seed"):
            del cfg["dataset"][key]
        cfg["dataloader"].update(shuffle=True, collate_fn={"_target_": "multimodal.collate", "pad_to": None})
        self.assertEqual(mm._config_problems(cfg, self.options(cfg)), [])

    def preflight(self, *arguments, **changes):
        """Run the preflight on a copy of the shipped configuration. changes: "a.b.c" -> value."""
        import copy

        import yaml

        cfg = copy.deepcopy(self.cfg)
        for path, value in changes.items():
            target = cfg
            *parents, last = path.split(".")
            for parent in parents:
                target = target[parent]
            target[last] = value
        config = self.folder / "config.yaml"
        config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err, \
                warnings.catch_warnings():
            warnings.simplefilter("ignore")
            status = mm.main(["preflight", "--config", str(config), *arguments])
        return status, [json.loads(line) for line in out.getvalue().splitlines()], err.getvalue()

    def test_a_configuration_that_cannot_be_read_gives_one_line(self):
        import copy

        import yaml

        def refused(pattern, text=None, **changes):
            if text is None:
                status, reports, err = self.preflight(**changes)
            else:
                (self.folder / "config.yaml").write_text(text, encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
                    status = mm.main(["preflight", "--config", str(self.folder / "config.yaml")])
                reports, err = out.getvalue(), err.getvalue()
            self.assertEqual((status, len(reports), len(err.splitlines())), (1, 0, 1), err)
            self.assertRegex(err, r"\Amultimodal.py: (error|problem): " + pattern)

        # A file that is no YAML or holds no settings.
        refused("config.yaml holds no settings", text="")
        refused("config.yaml holds no settings", text="- dataset\n- dataloader\n")
        refused(r"config.yaml is not valid YAML \(", text="dataset: [1, 2\nmodel: {")
        refused(r"config.yaml is not valid YAML \(", text="dataset:\n\t- 1\n")
        # A section that is missing, empty or another kind of value.
        for changes in ({"dataset": None}, {"dataset": "multimodal.load_rows"}, {"validation_dataset": [1]},
                        {"dataloader": None}, {"dataloader.collate_fn": None}, {"dataloader.collate_fn": "multimodal.collate"},
                        {"step_scheduler": None}, {"lr_scheduler": "cosine"}, {"distributed": "fsdp2"}, {"model": "flash"}):
            with self.subTest(changes=changes):
                refused(r"the configuration is not what the recipe reads \(", **changes)
        cfg = {key: value for key, value in self.cfg.items() if key != "step_scheduler"}
        refused("the configuration has no 'step_scheduler'", text=yaml.safe_dump(cfg))
        # An argument that the collate function does not take would only fail in the first update.
        for key in ("dataloader", "validation_dataloader"):
            refused(r"\w+: multimodal.collate takes no \['max_length'\]", **{key + ".collate_fn.max_length": 4096})
        cfg = copy.deepcopy(self.cfg)
        cfg["dataloader"]["collate_fn"]["pad_too"] = "block"
        self.assertEqual(mm._config_problems(cfg, self.options(cfg)), ["train: multimodal.collate takes no ['pad_too']"])

    def test_preflight_rejects_train_validation_leakage_before_encoding(self):
        from marine_fixture import Release

        release = Release(self.folder)
        release.splits["validation"][0]["split_group"] = " Train-1 "
        status, reports, error = self.preflight("--root", str(self.folder), "--sha256", release.pin())
        self.assertEqual((status, reports), (1, []))
        self.assertIn("validation.jsonl line 1: its split group is also in another split", error)

    SMALL = {"dataset.ranks": 2, "validation_dataset.ranks": 2, "dataset.global_batch_size": 2,
             "validation_dataset.global_batch_size": 2, "step_scheduler.global_batch_size": 2,
             "step_scheduler.val_every_steps": 1, "step_scheduler.ckpt_every_steps": 1,
             "lr_scheduler.lr_warmup_steps": 1}

    @unittest.skipUnless(SAMPLE and TEKKEN and find_spec("torch"), "Needs XIAOBOTS_SAMPLE_RELEASE, FLASH_TEKKEN and PyTorch")
    def test_preflight_on_the_sample_release(self):
        pin = sample_pin()
        release = ("--root", SAMPLE, "--sha256", pin, "--tekken", TEKKEN)
        # The shipped schedule is for thousands of rows: the six-row sample is read, counted and refused.
        status, reports, err = self.preflight(*release)
        train, validation, run = reports
        self.assertEqual(status, 1)
        self.assertEqual(err, "multimodal.py: error: val_every_steps 25 validates fewer than twice in a pass of 1 updates\n")
        self.assertEqual({k: train[k] for k in ("split", "rows", "images", "supervised_tokens", "longest", "order", "padding_rows")},
                         {"split": "train", "rows": 6, "images": 3, "supervised_tokens": 371, "longest": 619,
                          "order": "length", "padding_rows": 10})
        self.assertEqual((validation["rows"], validation["images"], validation["padding_rows"]), (3, 2, 13))
        self.assertEqual({k: run[k] for k in ("ranks", "global_batch_size", "updates_per_pass", "passes", "updates")},
                         {"ranks": 16, "global_batch_size": 16, "updates_per_pass": 1, "passes": 1, "updates": 1})
        # The same release with two ranks and a schedule that fits it.
        status, reports, err = self.preflight(*release, **self.SMALL)
        self.assertEqual((status, err), (0, ""))
        train, validation, run = reports
        self.assertEqual({k: run[k] for k in ("ranks", "updates_per_pass", "passes", "updates", "validations_per_pass",
                                              "warmup_updates")},
                         {"ranks": 2, "updates_per_pass": 3, "passes": 1, "updates": 3, "validations_per_pass": 3,
                          "warmup_updates": 1})
        self.assertEqual(run["versions"], mm.versions())
        self.assertEqual((train["padding_rows"], validation["padding_rows"]), (0, 1))
        ordered = train["padded_positions"]
        self.assertEqual(train["padding_share"], round(1 - train["positions"] / ordered, 4))
        # The digests are those of the check command, and both commands compare them.
        record = self.folder / "digests.json"
        with contextlib.redirect_stdout(io.StringIO()) as out, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(mm.main(["check", SAMPLE, pin, "--tekken", TEKKEN, "--write-digests", str(record)]), 0)
        checked = {r["split"]: r for r in map(json.loads, out.getvalue().splitlines())}
        for report in (train, validation):
            for key in ("rows", "images", "supervised_tokens", "longest", "encoding_sha256"):
                self.assertEqual(report[key], checked[report["split"]][key])
        self.assertEqual(self.preflight(*release, "--digests", str(record), **self.SMALL)[0], 0)
        written = json.loads(record.read_text())
        written["digests"]["train"] = "0" * 64
        record.write_text(json.dumps(written))
        status, _, err = self.preflight(*release, "--digests", str(record), **self.SMALL)
        self.assertEqual((status, "Encoding digest mismatch for train" in err, len(err.splitlines())), (1, True, 1))
        # Other padding choices: the release's order with one length per update, and a static length.
        small = dict(self.SMALL, **{"dataloader.collate_fn.pad_to": 1024, "validation_dataloader.collate_fn.pad_to": 1024})
        status, reports, _ = self.preflight(*release, **small)
        self.assertEqual((status, reports[0]["padded_positions"]), (0, 6 * 1024))
        self.assertLess(ordered, 6 * 1024 / 2)
        small = dict(self.SMALL, **{"dataset.order": "file", "dataloader.collate_fn.pad_to": None})
        status, reports, _ = self.preflight(*release, **small)
        self.assertEqual((status, reports[0]["order"], reports[0]["padding_share"]), (0, "file", 0))
        # What stops the operator before a launch.
        for changes, pattern in (
                ({"dataset.max_positions": 600, "validation_dataset.max_positions": 600}, r"sample-\d+ needs \d+ positions, limit is 600"),
                ({"dataset.max_positions": 8192, "validation_dataset.max_positions": 8192}, "at most the release's 4096"),
                ({"dataloader.collate_fn.pad_to": 512}, "Refusing to truncate"),
                ({"lr_scheduler.lr_warmup_steps": 3}, "lr_warmup_steps 3 is not shorter than the run of 3 updates"),
                ({"step_scheduler.val_every_steps": 2, "step_scheduler.ckpt_every_steps": 2}, None),
                ({"step_scheduler.val_every_steps": 3, "step_scheduler.ckpt_every_steps": 3}, "fewer than twice"),
                ({"dataloader.shuffle": True}, "problem: dataloader.shuffle must be false"),
                ({"dataset.block": 2}, "do not fit multimodal.load_rows"),
                ({"dataset.split": "test"}, "problem: train: the dataset must be"),
        ):
            status, _, err = self.preflight(*release, **dict(self.SMALL, **changes))
            if pattern is None:
                self.assertEqual((status, err), (0, ""))
            else:
                self.assertEqual(status, 1, changes)
                self.assertRegex(err, pattern)
                self.assertEqual(len(err.splitlines()), 1, err)
        # Without the reviewed pin, a release folder or a configuration there is one line and no traceback.
        status, reports, err = self.preflight("--root", SAMPLE, "--tekken", TEKKEN, **self.SMALL)
        self.assertEqual((status, reports), (1, []))
        self.assertEqual(err, "multimodal.py: error: expected_sha256 must be the SHA-256 of manifest.json "
                              "(64 lower-case hex digits)\n")
        status, _, err = self.preflight("--root", str(self.folder), "--sha256", pin, "--tekken", TEKKEN, **self.SMALL)
        self.assertEqual((status, err), (1, "multimodal.py: error: manifest.json: Missing or symlinked manifest.json\n"))
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(mm.main(["preflight", "--config", str(self.folder / "absent.yaml")]), 1)
        self.assertRegex(err.getvalue(), r"\Amultimodal.py: error: .*No such file or directory.*\n\Z")
        (self.folder / "empty.yaml").write_text("recipe: other\n")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(mm.main(["preflight", "--config", str(self.folder / "empty.yaml")]), 1)
        self.assertEqual(err.getvalue(), "multimodal.py: error: the configuration has no 'dataset'\n")

    @unittest.skipUnless(SAMPLE and TEKKEN and find_spec("torch"), "Needs XIAOBOTS_SAMPLE_RELEASE, FLASH_TEKKEN and PyTorch")
    def test_preflight_needs_only_the_training_and_validation_files(self):
        import shutil

        pin = sample_pin()
        record = self.folder / "digests.json"
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(mm.main(["check", SAMPLE, pin, "--tekken", TEKKEN, "--write-digests", str(record)]), 0)
        # A training host that was given neither the test split nor the grading files nor the test pictures.
        part = self.folder / "release"
        shutil.copytree(SAMPLE, part)
        (part / "test.jsonl").unlink()
        shutil.rmtree(part / "eval")
        used = {path for split in ("train", "validation") for line in (part / f"{split}.jsonl").read_text().splitlines()
                for path in json.loads(line).get("images", [])}
        for picture in (part / "media").iterdir():
            if f"media/{picture.name}" not in used:
                picture.unlink()
        self.assertLess(len(used), len(list(Path(SAMPLE, "media").iterdir())))
        status, reports, err = self.preflight("--root", str(part), "--sha256", pin, "--tekken", TEKKEN,
                                              "--digests", str(record), **self.SMALL)
        self.assertEqual((status, err, [report.get("split") for report in reports]), (0, "", ["train", "validation", None]))
        # The check command is for the whole release.
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(mm.main(["check", str(part), pin]), 1)
        self.assertEqual(err.getvalue(), "multimodal.py: error: Missing or symlinked test.jsonl\n")


if __name__ == "__main__":
    unittest.main()
