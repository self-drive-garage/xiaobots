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

    def test_grades_and_report_keep_original_subset_separate(self):
        write_tasks(self.root)
        (self.root / "runs/fixture/flash").mkdir(parents=True)
        run = grade.run_directory("fixture")
        contracts = grade.read(self.root / "knowledge/contracts.json")
        grade.write(run / "flash-code.json", {k: {"status": "pass"} for k in contracts})
        client = Mock(model=bench.HOSTS["flash"][1], port=1)
        client.request.return_value = (
            {"content": "Synthetic response"},
            {"input": 10, "generated": 2, "finish": "stop", "stream_s": 0.1},
        )
        for suite, key in bench.work_items("all"):
            self.assertEqual(bench.run(client, run / "flash", suite, key, 1), "complete")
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
        result.rename(run / "missing.json")
        with self.assertRaisesRegex(ValueError, "167 knowledge"):
            grade.scores(run)


if __name__ == "__main__":
    unittest.main()
