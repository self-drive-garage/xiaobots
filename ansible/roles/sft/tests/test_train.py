import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

import torch

ROLE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROLE / "files"), str(ROLE / "tests")]
import small
import train


class TrainTest(unittest.TestCase):
    """Whole runs on miniature checkpoints and the published examples."""

    @classmethod
    def setUpClass(cls):
        cls.folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        small.write_deepseek(cls.folder / "deepseek")
        small.write_qwen(cls.folder / "qwen")

    def start(self, model="deepseek", **changes):
        run = Path(tempfile.mkdtemp(dir=self.folder))
        shutil.copytree(ROLE / "examples", run / "data")
        (run / "settings.json").write_text(json.dumps({
            "model": model, "model_path": str(self.folder / model), "devices": ["cpu"], "rank": 4, "seed": 0,
            "learning_rate": 0.02, "epochs": 3, "examples_per_step": 2, "max_tokens": 16384, "max_gap_to_server": 0.1,
            "max_start_loss": 100, "reserve_gib": 0, **changes}))
        self.call(train.prepare, run)
        return run

    def call(self, function, *arguments):
        output = StringIO()
        with redirect_stdout(output):
            function(*arguments)
        return output.getvalue()

    def test_a_deepseek_run_saves_a_candidate_that_scores_as_it_did_in_training(self):
        self.check_whole_run("deepseek", "merged")

    def test_a_qwen_run_saves_a_candidate_that_scores_as_it_did_in_training(self):
        self.check_whole_run("qwen", "adapter")

    def check_whole_run(self, name, output):
        run = self.start(name)
        samples = json.loads((run / "samples.json").read_text())
        self.assertEqual({split: len(rows) for split, rows in samples.items()}, {"train": 4, "validation": 2, "test": 2})
        self.call(train.train, run)
        report = json.loads((run / "report.json").read_text())
        validation = [entry["validation"] for entry in report["history"] if "validation" in entry]
        self.assertEqual(sum("step" in entry for entry in report["history"]), 6)
        self.assertLess(min(validation), validation[0] - 0.1)
        self.assertLess(report["test"]["after"], report["test"]["before"] - 0.1)
        self.assertEqual(report["test"]["examples"], 2)
        self.assertEqual(report["candidate"], str(run / output))
        self.assertFalse((run / f"{output}.unfinished").exists())
        Model, Chat = train.parts_of(name)
        model = Model.saved_candidate(self.folder / name, run / output, Chat(self.folder / name).tokenizer, ["cpu"])
        self.assertAlmostEqual(train.mean(train.score(model, samples["validation"])), min(validation), places=5)

    def test_no_candidate_without_an_improvement(self):
        run = self.start(learning_rate=1e-12, epochs=5)
        output = self.call(train.train, run)
        report = json.loads((run / "report.json").read_text())
        self.assertIsNone(report["candidate"])
        self.assertNotIn("test", report)
        self.assertIn("after epoch 2", output)
        self.assertNotIn("after epoch 3", output)
        self.assertFalse(list(run.glob("merged*")))

    def test_training_stops_if_the_live_server_disagrees(self):
        run = self.start(epochs=1)
        samples = json.loads((run / "samples.json").read_text())
        Model, Chat = train.parts_of("deepseek")
        model = Model(self.folder / "deepseek", Chat(self.folder / "deepseek").tokenizer, ["cpu"])
        with torch.no_grad():
            right = train.losses(model, [samples["validation"][1]])[0].tolist()
        (run / "reference.json").write_text(json.dumps([{"sample": 1, "losses": right}]))
        self.assertIn("differs by 0.0000", self.call(train.train, run))
        (run / "reference.json").write_text(json.dumps([{"sample": 1, "losses": [loss + 0.2 for loss in right]}]))
        with self.assertRaisesRegex(SystemExit, "does not behave like the live server"):
            self.call(train.train, run)

    def test_examples_over_the_limit_are_named(self):
        with self.assertRaisesRegex(SystemExit, r"(?s)train.jsonl line 1: message \d+ ends at token \d+, over the limit of 300.*test.jsonl line 2"):
            self.start(max_tokens=300)

    def test_a_full_disk_stops_the_run_early(self):
        with self.assertRaisesRegex(SystemExit, "GB of disk space, and only 0 GB are free"):
            self.start(reserve_gib=2**40)

    def test_a_model_that_starts_far_too_bad_is_not_trained(self):
        with self.assertRaisesRegex(SystemExit, "something is wrong with this copy of the model"):
            self.call(train.train, self.start(max_start_loss=4))

    def test_an_adapter_without_a_gradient_is_an_error(self):
        a, b = (torch.ones(2, requires_grad=True) for _ in range(2))
        parameters = {"x.a": a, "x.b": b}
        with self.assertRaisesRegex(RuntimeError, "x.a"):
            train.check_gradients(parameters, False)
        a.grad, b.grad = torch.zeros(2), torch.ones(2)
        train.check_gradients(parameters, True)
        with self.assertRaisesRegex(RuntimeError, "x.a"):
            train.check_gradients(parameters, False)
        a.grad, b.grad = torch.ones(2), torch.tensor([1.0, torch.nan])
        with self.assertRaisesRegex(RuntimeError, "x.b"):
            train.check_gradients(parameters, False)

    def test_every_step_follows_the_mean_loss_of_its_examples(self):
        rows = [{"line": n, "ids": [n] * size, "labels": [-100, *range(10 * n, 10 * n + size - 1)]} for n, size in enumerate((3, 5, 8, 4, 6), 1)]

        class Toy:
            """Each learned token pulls with the strength of its label. The validation loss improves by itself."""

            def __init__(self, strength):
                self.a, self.b, self.strength = torch.ones(1, requires_grad=True), torch.ones(1, requires_grad=True), strength
                self.level, self.seen, self.steps = 1.0, [], []

            def parameters(self):
                return {"x.a": self.a, "x.b": self.b}

            def losses(self, ids, labels):
                labels = labels[labels >= 0]
                if not torch.is_grad_enabled():
                    self.level *= 0.9
                    return torch.full(labels.shape, self.level)
                self.seen += ids[:, 0].tolist()
                return self.a * self.b * labels * self.strength

        class Recorder(torch.optim.SGD):
            """Writes down what each step would do, and leaves the model alone."""

            def zero_grad(self):
                super().zero_grad()
                model.seen.clear()

            def step(self):
                model.steps.append((self.param_groups[0]["lr"], model.a.grad.item(), model.b.grad.item(), model.seen[:]))

        for strength, size, epochs, steps_per_epoch in ((1e-3, 5, 20, 1), (1e-3, 2, 7, 3), (1, 2, 7, 3)):
            model, settings = Toy(strength), {"epochs": epochs, "examples_per_step": size, "learning_rate": 0.5, "seed": 0, "max_start_loss": 4}
            with mock.patch.object(torch.optim, "AdamW", Recorder), mock.patch.object(train, "BATCH_TOKENS", 12):
                train.learn(model, {"train": rows, "validation": rows}, settings, lambda *text, **numbers: None)
            for _, a, b, seen in model.steps:
                pulls = [label * strength for n in seen for label in rows[n - 1]["labels"][1:]]
                mean = sum(pulls) / len(pulls)
                self.assertAlmostEqual(a, min(mean, 2**-0.5), places=5)  # Both halves together are cut to a length of 1.
                self.assertEqual(a, b)
            orders = [[n for *_, seen in model.steps[start:start + steps_per_epoch] for n in seen] for start in range(0, len(model.steps), steps_per_epoch)]
            self.assertEqual([sorted(order) for order in orders], [[1, 2, 3, 4, 5]] * epochs)
            self.assertEqual(len({str(order) for order in orders}) > 1, size == 2)  # A batch is sorted by length, so one step per epoch looks the same.
            rates = [rate for rate, *_ in model.steps]
            self.assertEqual(rates[:2], [0.25, 0.5])  # A tenth of all steps warms up.
            self.assertEqual(rates[1:], sorted(set(rates[1:]), reverse=True))
            self.assertTrue(0 < rates[-1] < 0.02)

    def test_the_best_epoch_is_kept_and_not_the_last(self):
        class Toy:
            """Its loss is the distance of a * b from 1, which a large step overshoots."""
            a, b = torch.ones(1, requires_grad=True), torch.zeros(1, requires_grad=True)

            def parameters(self):
                return {"x.a": self.a, "x.b": self.b}

            def losses(self, ids, labels):
                return (self.a * self.b - 1).abs().expand(int((labels != -100).sum()))

        samples = {split: [{"line": 1, "ids": [1, 2], "labels": [-100, 2]}] for split in ("train", "validation")}
        model, history = Toy(), []
        settings = {"epochs": 9, "examples_per_step": 1, "learning_rate": 0.7, "seed": 0, "max_start_loss": 4}
        state = train.learn(model, samples, settings, lambda text, **numbers: history.append(numbers))
        validation = [entry["validation"] for entry in history if "validation" in entry]
        self.assertLess(min(validation), validation[-1])
        self.assertEqual(len(validation) - 1 - validation.index(min(validation)), 2)  # Two worse epochs end the training.
        self.assertAlmostEqual((state["x.a"] * state["x.b"] - 1).abs().item(), min(validation), places=6)

    def test_batches_hold_every_sequence_once_and_respect_the_limit(self):
        samples = [{"ids": [0] * length, "name": n} for n, length in enumerate((5000, 90, 9000, 4000, 100, 3000))]
        groups = train.batches(samples)
        self.assertEqual(sorted(s["name"] for group in groups for s in group), list(range(6)))
        self.assertEqual(groups[-1][-1]["name"], 2)
        for group in groups:
            self.assertTrue(len(group) == 1 or len(group) * max(len(s["ids"]) for s in group) <= train.BATCH_TOKENS)


if __name__ == "__main__":
    unittest.main()
