"""Exercise staged chats, the NeMo validation hook and retained checkpoint checks."""

import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_tokens


class ValidationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_jsonl_splits_only_on_physical_lines(self):
        messages = [{"role": "user", "content": "a\u2028b"},
                    {"role": "assistant", "content": "c\u2029d"}]
        row = json.dumps({"messages": messages}, ensure_ascii=False)
        path = self.root / "validation.jsonl"
        with patch.object(check_tokens, "DATA", self.root), patch.dict(check_tokens.ROWS, validation=2):
            path.write_bytes(f"{row}\r\n{row}\n".encode())
            self.assertEqual(check_tokens.read_examples("validation"), [{"conversation": messages}] * 2)
            path.write_text(row, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "needs 2 rows, got 1"):
                check_tokens.read_examples("validation")
            messages[1]["content"] = None
            path.write_text((json.dumps({"messages": messages}) + "\n") * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                check_tokens.read_examples("validation")

    def test_prompt_eos_and_assistant_mask(self):
        tokenizer = Mock()
        tokenizer.assistant_turn_markers.return_value = ([2], 4)
        messages = [{"content": "Q"}, {"content": "A"}]

        def check(ids, labels):
            check_tokens.check_turn(tokenizer, messages, ids, labels, "train line 1")

        ids, labels = [1, 2, 3, 4], [-100, -100, 3, 4]
        tokenizer.decode.side_effect = [check_tokens.PROMPT + "Q[/INST]", "[THINK][/THINK]A</s>"]
        check(ids, labels)
        self.assertEqual(tokenizer.decode.call_args_list, [
            call([1, 2], skip_special_tokens=False), call([3, 4], skip_special_tokens=False)
        ])
        with self.assertRaisesRegex(ValueError, "boundary"):
            check([4, 2, 3, 4], labels)
        tokenizer.decode.side_effect = ["wrong", check_tokens.PROMPT + "Q[/INST]"]
        with self.assertRaisesRegex(ValueError, "prompt"):
            check(ids, labels)
        with self.assertRaisesRegex(ValueError, "assistant"):
            check(ids, ids)

    def test_preflight_rejects_label_count_drift(self):
        for split, count in [("train", 205451), ("validation", 31666)]:
            check_tokens.check_count(split, count, "before training")
            with self.assertRaisesRegex(ValueError, split):
                check_tokens.check_count(split, count - 1, "before training")

    def test_baseline_precedes_optimizer_and_invalid_loss_aborts(self):
        events = Mock()

        class FakeRecipe:
            step_scheduler = SimpleNamespace(step=0)
            metric_logger_valid = events.logger
            log_val_metrics = events.log
            run_train_validation_loop = events.run

            def _run_validation_loader(self, *, step=None):
                metrics = events.validate(step=step)
                if metrics is None:
                    return {}
                self.log_val_metrics(SimpleNamespace(metrics=metrics, step=step))
                return {"val_loss": metrics["val_loss"]}

        module = "nemo_automodel.recipes.vlm.finetune"
        with patch.dict(sys.modules, {module: SimpleNamespace(FinetuneRecipeForVLM=FakeRecipe)}):
            from validation_recipe import ValidationRecipe

        recipe = ValidationRecipe()
        valid = {"val_loss": 1.2, "num_label_tokens": 31666}
        events.validate.return_value = valid
        recipe.run_train_validation_loop()
        self.assertEqual(events.mock_calls, [call.validate(step=-1), call.log(SimpleNamespace(metrics=valid, step=-1)),
                                             call.logger.flush(), call.run()])
        self.assertEqual(recipe._run_validation_loader(), {"val_loss": 1.2})
        for loss in (float("nan"), float("inf"), -1, True, False, "1", None):
            events.reset_mock()
            events.validate.return_value = dict(valid, val_loss=loss)
            with self.assertRaisesRegex(ValueError, "validation loss"):
                recipe.run_train_validation_loop()
            events.run.assert_not_called()
        for count in (0, 31665, 31666.0, None):
            events.validate.return_value = dict(valid, num_label_tokens=count)
            with self.assertRaisesRegex(ValueError, "tokens at step -1"):
                recipe.run_train_validation_loop()
            events.run.assert_not_called()
            with self.assertRaisesRegex(ValueError, "tokens at step 9"):
                recipe._run_validation_loader(step=9)
        events.validate.return_value = None
        with self.assertRaisesRegex(ValueError, "Missing validation loss"):
            recipe.run_train_validation_loop()

        events.reset_mock()
        recipe.step_scheduler.step = 62
        recipe.run_train_validation_loop()
        self.assertEqual(events.mock_calls, [call.run()])

    def write_log(self, name, rows):
        (self.root / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def final_files(self, best=309):
        steps = [-1] + sorted(list(range(9, 310, 10)) + [61, 123, 185, 247])
        self.assertEqual(check_tokens.STEPS, steps)
        records = [{"step": step, "num_label_tokens": 31666, "val_loss": 1.0} for step in steps]
        records[0]["val_loss"] = 0.1  # The baseline is never deployable.
        records[steps.index(best)]["val_loss"] = 0.5
        self.write_log("validation", records)
        self.training = [{"step": step, "epoch": step // 62, "loss": 0.9, "grad_norm": 1.5,
                          "num_label_tokens": 3314 if step % 62 < 45 else 3313} for step in range(310)]
        self.write_log("training", self.training)
        (self.root / "retained.json").write_text(json.dumps({"best": best, "latest": 309}), encoding="utf-8")
        for step in {best, 309}:
            model = self.root / f"epoch_{step // 62}_step_{step}" / "model"
            model.mkdir(parents=True)
            (model / "adapter_model.safetensors").write_bytes(bytes(1024))
            (model / "adapter_config.json").write_text("{}", encoding="utf-8")
        adapter = self.root / f"epoch_{best // 62}_step_{best}/model/adapter_model.safetensors"
        return adapter, records

    @patch.object(check_tokens, "check_adapter")
    def test_best_is_first_tied_minimum_and_cli_exports_only_its_name(self, reload):
        best, records = self.final_files(best=123)
        latest = self.root / "epoch_4_step_309/model/adapter_model.safetensors"
        records[-1]["val_loss"] = 0.5
        self.write_log("validation", records)
        self.assertEqual(check_tokens.verify_run(self.root, 31666), best)
        self.assertEqual(reload.call_args_list, [call(best, {}), call(latest, {})])
        with patch.object(sys, "argv", ["check_tokens.py", "--verify-run", str(self.root), "31666"]), \
                patch("builtins.print") as output:
            check_tokens.main()
            output.assert_called_once_with("epoch_1_step_123")
        latest.rename(latest.with_suffix(".missing"))
        with self.assertRaisesRegex(ValueError, "LoRA"):
            check_tokens.verify_run(self.root, 31666)

    @patch.object(check_tokens, "check_adapter")
    def test_retained_steps_must_match_measurements(self, reload):
        self.final_files(best=247)
        manifest = self.root / "retained.json"
        for bad in ({"best": 309, "latest": 309}, {"best": 247, "latest": 299},
                    {"best": 247.0, "latest": 309}, {"best": 247, "latest": 309, "other": 9}, None):
            manifest.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Retained"):
                check_tokens.verify_run(self.root, 31666)
        manifest.write_text(json.dumps({"best": 247, "latest": 309}), encoding="utf-8")
        extra = self.root / "epoch_0_step_9"
        extra.mkdir()
        with self.assertRaisesRegex(ValueError, "LoRA"):
            check_tokens.verify_run(self.root, 31666)
        extra.rmdir()
        for path in (manifest, self.root / "training.jsonl", self.root / "validation.jsonl",
                     self.root / "epoch_3_step_247/model/adapter_model.safetensors"):
            real = path.rename(path.with_suffix(".backup"))
            path.symlink_to(real)
            with self.assertRaisesRegex(ValueError, "symlinked"):
                check_tokens.verify_run(self.root, 31666)
            real.replace(path)
        reload.assert_not_called()

    @patch.object(check_tokens, "check_adapter")
    def test_training_steps_and_per_epoch_label_counts(self, reload):
        _, records = self.final_files(best=61)
        rows = self.training
        self.write_log("training", rows[:70])
        self.write_log("validation", [row for row in records if row["step"] <= 69])
        self.assertEqual(check_tokens.selection(self.root, 69), {"latest": 69, "best": 61})
        for step in (-1, 68, 69.0, 310):
            with self.assertRaisesRegex(ValueError, "checkpoint step"):
                check_tokens.selection(self.root, step)
        self.write_log("validation", records)
        with self.assertRaisesRegex(ValueError, "validation steps"):
            check_tokens.selection(self.root, 69)
        for bad in (rows[1:], rows[:-1], rows[:62] + rows[61:], rows[::-1]):
            self.write_log("training", bad)
            with self.assertRaisesRegex(ValueError, "training steps"):
                check_tokens.verify_run(self.root, 31666)
        for change in ({"epoch": 0}, {"loss": float("nan")}, {"grad_norm": float("inf")},
                       {"num_label_tokens": 3314.0}, {"num_label_tokens": 0}, {"loss": False}):
            self.write_log("training", rows[:62] + [dict(rows[62], **change)] + rows[63:])
            with self.assertRaisesRegex(ValueError, "step 62"):
                check_tokens.verify_run(self.root, 31666)
        # A repeated or skipped sample can leave the run-wide token sum unchanged.
        rows[61]["num_label_tokens"] += 1
        rows[62]["num_label_tokens"] -= 1
        self.write_log("training", rows[:70])
        with self.assertRaisesRegex(ValueError, "205451.*epoch 0"):
            check_tokens.selection(self.root, 69)
        self.write_log("training", rows)
        with self.assertRaisesRegex(ValueError, "205451.*epoch 0"):
            check_tokens.verify_run(self.root, 31666)
        reload.assert_not_called()

    @patch.object(check_tokens, "check_adapter")
    def test_all_measurements_and_adapter_required(self, reload):
        adapter, records = self.final_files()
        adapter.with_name("adapter_config.json").unlink()
        with self.assertRaisesRegex(ValueError, "LoRA"):
            check_tokens.verify_run(self.root, 31666)
        adapter.with_name("adapter_config.json").write_text("{}", encoding="utf-8")

        def verify(rows):
            self.write_log("validation", rows)
            return check_tokens.verify_run(self.root, 31666)

        self.assertEqual(verify(records), adapter)
        reload.assert_called_once_with(adapter, {})
        for rows in (records[1:], records[:-1], records[:2] + records[1:], records[::-1]):
            with self.assertRaisesRegex(ValueError, "steps"):
                verify(rows)
        for change in ({"num_label_tokens": 31666.0}, {"val_loss": float("inf")}, {"val_loss": False}):
            with self.assertRaisesRegex(ValueError, "step 19"):
                verify(records[:2] + [dict(records[2], **change)] + records[3:])
        with self.assertRaisesRegex(ValueError, "line 1"):
            verify([{}] + records[1:])
        old = adapter.parent.parent.rename(self.root / "old")
        with self.assertRaisesRegex(ValueError, "LoRA"):
            verify(records)
        adapter.parent.parent.symlink_to(old, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "LoRA"):
            verify(records)

    @unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "requires trainer dependencies")
    def test_reload_real_adapter_and_reject_corrupt_or_unchanged_weights(self):
        import torch
        from safetensors.torch import save_file

        adapter, _ = self.final_files()
        target = "model.language_model.layers.0.self_attn.q_proj"
        config = {"peft_type": "LORA", "r": 256, "lora_alpha": 512, "target_modules": [target]}
        adapter.with_name("adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reload"):
            check_tokens.verify_run(self.root, 31666)
        a = f"base_model.model.{target}.lora_A.weight"
        b = f"base_model.model.{target}.lora_B.weight"
        weights = {a: torch.ones(256, 32), b: torch.zeros(65, 256)}
        weights[b][-1, -1] = 1  # Exercise the second block of the CPU update check.
        save_file(weights, adapter)
        self.assertEqual(check_tokens.verify_run(self.root, 31666), adapter)
        for metadata in (dict(config, r=16), dict(config, lora_alpha=32), dict(config, r=16, lora_alpha=32)):
            with self.assertRaisesRegex(ValueError, "configuration"):
                check_tokens.check_adapter(adapter, metadata)
        for invalid in (
            {a: weights[a]},
            {a: torch.ones(16, 32), b: torch.ones(24, 16)},
            {a: weights[a], b: torch.ones(24, 16)},
            {a: weights[a], b: torch.full_like(weights[b], float("nan"))},
            {a: weights[a], b: torch.zeros_like(weights[b])},
            {a: weights[a], b: torch.tensor([[1.0, -1.0] * 128])},
        ):
            save_file(invalid, adapter)
            with self.assertRaisesRegex(ValueError, "LoRA"):
                check_tokens.verify_run(self.root, 31666)


if __name__ == "__main__":
    unittest.main()
