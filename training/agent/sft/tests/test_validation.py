"""Exercise the staged reader, NeMo baseline hook and host-side output checks."""

import json
import sys
import tempfile
import unittest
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

    def test_baseline_precedes_optimizer_and_invalid_loss_aborts(self):
        events = Mock()

        class FakeRecipe:
            metric_logger_valid = events.logger
            _run_validation_loader = events.validate
            run_train_validation_loop = events.run

        module = "nemo_automodel.recipes.vlm.finetune"
        with patch.dict(sys.modules, {module: SimpleNamespace(FinetuneRecipeForVLM=FakeRecipe)}):
            from validation_recipe import ValidationRecipe

        recipe = ValidationRecipe()
        events.validate.return_value = {"val_loss": 1.2}
        recipe.run_train_validation_loop()
        self.assertEqual(events.mock_calls, [call.validate(step=-1), call.logger.flush(), call.run()])
        self.assertEqual(recipe._run_validation_loader(), {"val_loss": 1.2})
        self.assertEqual(events.mock_calls[-2:], [call.validate(step=None), call.logger.flush()])
        for result in ({}, {"val_loss": float("nan")}, {"val_loss": -1}):
            events.reset_mock()
            events.validate.return_value = result
            with self.assertRaisesRegex(ValueError, "validation loss"):
                recipe.run_train_validation_loop()
            events.run.assert_not_called()

    def test_all_measurements_and_adapter_required(self):
        adapter = self.root / "epoch_0_step_61/model/adapter_model.safetensors"
        with self.assertRaisesRegex(ValueError, "LoRA"):
            check_tokens.verify_run(self.root, 42)
        adapter.parent.mkdir(parents=True)
        adapter.write_bytes(bytes(1024))
        records = [{"step": step, "num_label_tokens": 42, "val_loss": 1.0}
                   for step in [-1, 9, 19, 29, 39, 49, 59, 61]]

        def verify(rows):
            (self.root / "validation.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            return check_tokens.verify_run(self.root, 42)

        self.assertEqual(verify(records), adapter)
        for rows in (records[1:], records[:-1], records[:2] + records[1:], records[::-1]):
            with self.assertRaisesRegex(ValueError, "steps"):
                verify(rows)
        for change in ({"num_label_tokens": 41}, {"val_loss": float("inf")}, {"val_loss": False}):
            with self.assertRaisesRegex(ValueError, "step 19"):
                verify(records[:2] + [dict(records[2], **change)] + records[3:])


if __name__ == "__main__":
    unittest.main()
