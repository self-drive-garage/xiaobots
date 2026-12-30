"""Exercise staged chats, the NeMo validation hook and final checkpoint checks."""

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

    def final_files(self):
        adapter = self.root / "epoch_0_step_61/model/adapter_model.safetensors"
        adapter.parent.mkdir(parents=True)
        records = [{"step": step, "num_label_tokens": 31666, "val_loss": 1.0}
                   for step in [-1, 9, 19, 29, 39, 49, 59, 61]]
        (self.root / "validation.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        return adapter, records

    @patch.object(check_tokens, "check_adapter")
    def test_all_measurements_and_adapter_required(self, reload):
        adapter, records = self.final_files()
        adapter.write_bytes(bytes(1024))
        with self.assertRaisesRegex(ValueError, "LoRA"):
            check_tokens.verify_run(self.root, 31666)
        adapter.with_name("adapter_config.json").write_text("{}", encoding="utf-8")

        def verify(rows):
            (self.root / "validation.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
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
        old = adapter.parent.parent.rename(self.root / "epoch_0_step_60")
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
        adapter.write_bytes(bytes(1024))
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
