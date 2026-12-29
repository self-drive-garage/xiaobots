"""Grade a synthetic run with no private questions, solutions or saved responses."""

import io
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import bench
import grade
import report
from ops import verify_code
import code_checks


def write_tasks(root):
    knowledge = root / "knowledge"
    knowledge.mkdir()
    rubric = {"criteria": [f"Criterion {i}" for i in range(5)], "required": [1, 2]}
    questions, index, rubrics, contracts = {}, {}, {}, {}
    for n in range(1, 168):
        key = f"{n:02}"
        questions[key] = f"Synthetic question {n}"
        # 52 historical groups and 16 new ones with multiple questions per group.
        group = (n - 1) % 52 if n <= 56 else 52 + (n - 57) % 16
        category = "implementation" if n <= 49 else "concept"
        index[key] = {"split": "test", "line": n, "group": f"g{group}", "category": category}
        rubrics[key] = rubric
        if n <= 16:
            contracts[key] = f"Implement f{n}()"
    grade.write(knowledge / "questions.json", questions)
    grade.write(knowledge / "index.json", index)
    grade.write(knowledge / "rubric.json", rubrics)
    grade.write(knowledge / "contracts.json", contracts)
    for n in range(1, 11):
        case = root / "engineering" / f"{n:02}"
        (case / "input").mkdir(parents=True)
        (case / "input/TASK.md").write_text(f"Review sample {n}")
        (case / "input/sample.txt").write_text(f"Sample text {n}")
        kind = {1: "regression", 10: "control"}.get(n, "transfer")
        grade.write(case / "rubric.json", dict(rubric, group=f"review-{n}", kind=kind))


class GradingTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for module in (bench, grade, report):
            stack.enter_context(patch.object(module, "ROOT", self.root))
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(patch.object(grade, "MODELS", ["flash"]))

    def test_archived_and_nonlocal_paths_are_rejected(self):
        for name in ("base", "Base", "review", "pilot-v1", "extractor-v1", "../base", "/tmp"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                bench.run_name(name)
        (self.root / "runs").mkdir()
        (self.root / "runs/linked").symlink_to(self.root)
        with self.assertRaises(ValueError):
            grade.run_directory("linked")

    def test_interrupted_write_preserves_the_blinding_key_and_removes_temp_file(self):
        key = self.root / "key.json"
        grade.write(key, {"original": True})
        with self.assertRaises(TypeError):
            grade.write(key, {"partial": "write", "bad": object()})
        self.assertEqual(grade.read(key), {"original": True})
        self.assertEqual(list(self.root.iterdir()), [key])

    def test_refuse_symlinked_review_and_key_before_blinding(self):
        for name in ("review", "key.json"):
            path = self.root / name
            path.symlink_to(self.root)
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                grade.packets(self.root)
            path.unlink()

    def trial(self):
        write_tasks(self.root)
        (self.root / "runs/fixture/flash").mkdir(parents=True)
        run = grade.run_directory("fixture")
        contracts = grade.read(self.root / "knowledge/contracts.json")
        checker = self.root / "knowledge/check.py"
        checker.write_text("synthetic evaluator")
        self.source = {"dataset": grade.release.DIGEST, "answers": contracts}
        reference = patch.object(grade, "references", return_value=self.source)
        reference.start()
        self.addCleanup(reference.stop)
        client = Mock(model=bench.HOSTS["flash"][1], port=1)
        client.request.return_value = (
            {"content": "Synthetic response"},
            {"input": 10, "generated": 2, "finish": "stop", "stream_s": 0.1},
        )
        for suite, key in bench.work_items("all"):
            self.assertEqual(bench.run(client, run / "flash", suite, key, 1), "complete")
        config = code_checks.configuration(run, contracts, checker)

        def passing(task):
            key, _ = task
            return key, {"id": key, "status": "pass", "passed": 3, "total": 3}

        with patch.object(verify_code, "CHECKER", checker), patch.object(
            verify_code, "check", side_effect=passing
        ):
            verify_code.evaluate(run, "reference", contracts, config, self.source)
            verify_code.evaluate(run, "flash", contracts, config, None)
        return run

    def test_reject_changed_or_incomplete_outcomes_before_blinding(self):
        run = self.trial()
        record = run / "flash/knowledge-01.json"
        row = grade.read(record)
        for change in [dict(answer="replaced"), dict(status="timeout")]:
            grade.write(record, dict(row, **change))
            with self.assertRaisesRegex(ValueError, "input changed"):
                grade.packets(run)
        grade.write(record, row)
        path = run / "flash-code.json"
        batch = grade.read(path)
        for status in ("review", "no_answer"):
            batch["results"]["01"] = {"id": "01", "status": status}
            grade.write(path, batch)
            with self.assertRaisesRegex(ValueError, "executable"):
                grade.packets(run)
        grade.write(record, dict(row, status="timeout"))
        batch["inputs"]["01"] = code_checks.submission(grade.read(record))
        batch["results"]["01"] = {"id": "01", "status": "pass", "passed": 3, "total": 3}
        grade.write(path, batch)
        with self.assertRaisesRegex(ValueError, "unfinished"):
            grade.packets(run)

    def test_evaluator_rejects_unresolved_and_linked_submissions_before_execution(self):
        run = self.trial()
        contracts = self.source["answers"]
        config = grade.read(run / "flash-code.json")["configuration"]
        path = run / "flash/knowledge-01.json"
        with patch.object(verify_code, "check") as execute:
            grade.write(path, dict(grade.read(path), status="error"))
            with self.assertRaisesRegex(ValueError, "Unresolved"):
                verify_code.evaluate(run, "flash", contracts, config, None)
            path.unlink()
            path.symlink_to(run / "flash/knowledge-02.json")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                verify_code.evaluate(run, "flash", contracts, config, None)
            execute.assert_not_called()

    def test_calibration_cannot_be_lost_replaced_or_reused(self):
        run = self.trial()
        path = run / "reference-code.json"
        saved = grade.read(path)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            grade.packets(run)
        grade.write(path, saved)
        for key in ("checker_sha256", "image", "contracts_sha256", "run"):
            with self.subTest(key=key):
                grade.write(path, dict(saved, configuration=dict(saved["configuration"], **{key: "changed"})))
                with self.assertRaisesRegex(ValueError, "Stale"):
                    grade.packets(run)
        grade.write(path, dict(saved, dataset="b" * 64))
        with self.assertRaisesRegex(ValueError, "pinned"):
            grade.packets(run)
        grade.write(path, saved)
        model_path = run / "flash-code.json"
        grade.write(model_path, dict(grade.read(model_path), calibration_sha256="stale"))
        with self.assertRaisesRegex(ValueError, "calibration"):
            grade.packets(run)

    def test_confirmation_is_limited_to_frozen_candidate_format_errors(self):
        run = self.trial()
        contracts = self.source["answers"]
        path = run / "flash-code.json"
        batch = grade.read(path)
        config = batch["configuration"]
        record = {"id": "01", "status": "review", "passed": 0, "total": 3}
        checker = self.root / "knowledge/check.py"

        def confirm(*keys):
            return verify_code.evaluate(run, "flash", contracts, config, None, keys)

        with patch.object(verify_code, "CHECKER", checker), patch.object(verify_code, "check") as execute:
            with self.assertRaises(ValueError):
                confirm("01")  # Already passed.
            with self.assertRaises(ValueError):
                verify_code.evaluate(run, "reference", contracts, config, None, ["01"])
            batch["results"]["01"] = dict(record, reason="container timeout")
            grade.write(path, batch)
            with self.assertRaises(ValueError):
                confirm("01")
            batch["results"]["01"] = dict(record, reason="missing-interface")
            grade.write(path, batch)
            with self.assertRaises(ValueError):
                confirm("01", "02")
            self.assertEqual(grade.read(path), batch)
            result = confirm("01")
            self.assertEqual(result["01"]["status"], "fail")
            self.assertEqual(result["01"]["review"], batch["results"]["01"])
            self.assertEqual(result["02"], batch["results"]["02"])
            grade.packets(run)
            execute.assert_not_called()

    def test_grades_and_report_keep_original_subset_separate(self):
        run = self.trial()
        grade.packets(run)
        keys = grade.read(run / "key.json")
        self.assertEqual(len(keys), 177)
        packet = grade.read(run / "review/knowledge-167.json")
        self.assertEqual(set(packet["answers"]), {keys["flash/knowledge-167"][0]})
        grades = {}
        for task, (label, _) in keys.items():
            added = task.startswith("flash/knowledge-") and int(task.split("-")[-1]) > 56
            grades[label] = ["00000" if added else "11111", "fixture"]
        grade.write(run / "review/grades-fixture.json", grades)
        grade.scores(run)
        summary = grade.read(run / "summary.json")["flash"]
        self.assertEqual((summary["knowledge"], summary["questions_total"]), (56, 167))
        self.assertEqual(summary["group_percent"], round(100 * 52 / 68, 1))
        self.assertEqual(summary["original"]["group_percent"], 100)
        self.assertEqual((summary["code"], summary["code_total"]), (16, 16))
        html = report.build(run).read_text()
        self.assertIn("Knowledge / 167", html)
        self.assertIn("Knowledge / 56", html)
        self.assertIn("knowledge-167", html)
        self.assertIn("Excluding related / 164", html)
        self.assertEqual(summary["near_transfer"]["knowledge"], 1)
        self.assertEqual(summary["excluding_near_transfer"]["knowledge"], 55)

        rubric_path = self.root / "knowledge/rubric.json"
        original = rubric_path.read_text()
        rubric_path.write_text(original.replace("Criterion 0", "Later edit"))
        with self.assertRaisesRegex(ValueError, "grading inputs changed"):
            grade.scores(run)
        self.assertEqual(report.build(run).read_text(), html)
        rubric_path.write_text(original)

        batch = run / "flash-code.json"
        original = batch.read_text()
        obj = grade.read(batch)
        obj["results"]["01"] = {"id": "01", "status": "review", "reason": "container timeout"}
        grade.write(batch, obj)
        with self.assertRaisesRegex(ValueError, "executable review"):
            grade.scores(run)
        batch.write_text(original)

        # Partial cohorts can include new answers that have not been blinded yet.
        (run / "qwen").mkdir()
        other = dict(grade.read(run / "flash/knowledge-167.json"), model=bench.HOSTS["qwen"][1])
        grade.write(run / "qwen/knowledge-167.json", other)
        with patch.object(grade, "MODELS", ["flash", "qwen"]):
            grade.scores(run, interim=True)
            self.assertEqual(list(grade.read(run / "summary.json")), ["flash"])
            with self.assertRaisesRegex(ValueError, "167 knowledge"):
                grade.scores(run)

        result = run / "flash/knowledge-167.json"
        grade.write(result, dict(grade.read(result), answer="Changed response"))
        with self.assertRaisesRegex(ValueError, "answer changed"):
            grade.scores(run)
        self.assertEqual(report.build(run).read_text(), html)
        result.rename(run / "missing.json")
        with self.assertRaisesRegex(ValueError, "167 knowledge"):
            grade.scores(run)


if __name__ == "__main__":
    unittest.main()
