"""Verify both sides of the controller / candidate boundary without real inputs."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import prepare
from paths import CODE, REPO, private_root


def row(label):
    return {
        "task_type": "implementation",
        "split_group": f"group-{label}",
        "sources": ["private marker"],
        "messages": [
            {"role": "user", "content": f"Question {label}"},
            {"role": "assistant", "content": "reference answer"},
        ],
    }


class PrepareTest(unittest.TestCase):
    def setUp(self):
        self.splits = {
            "train": [row("train")],
            "validation": [row(f"v{n}") for n in range(1, 34)],
            "test": [row(n) for n in range(1, 168)],
        }
        self.contracts = {f"{n:02}": f"Implement f{n}" for n in range(1, 17)}

    def test_only_selected_prompts_leave_the_controller(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        folder = root / "knowledge"
        folder.mkdir()
        (folder / "contracts.json").write_text(json.dumps(self.contracts))
        stack.enter_context(patch.object(prepare, "ROOT", root))
        load = stack.enter_context(
            patch.object(prepare.release, "load_verified", return_value=self.splits)
        )
        stack.enter_context(redirect_stdout(io.StringIO()))
        prepare.export()
        load.assert_called_once_with(prepare.SFT)
        questions = json.loads((folder / "questions.json").read_text())
        index = json.loads((folder / "index.json").read_text())
        self.assertEqual(set(index), set(questions))
        self.assertEqual(len(questions), 170)
        self.assertEqual({k for k in questions if k.startswith("v")}, {"v30", "v32", "v33"})
        self.assertEqual(questions["01"], "Question 1\n\nImplement f1")
        self.assertEqual(questions["167"], "Question 167")
        self.assertEqual(
            index["167"],
            {"split": "test", "line": 167, "group": "group-167", "category": "implementation"},
        )
        for marker in ("reference answer", "Question train", "private marker", "group-"):
            self.assertNotIn(marker, json.dumps(questions))

    def test_rejects_missing_or_misplaced_contracts(self):
        for key in ("v30", "999"):
            contracts = dict(self.contracts)
            contracts[key] = contracts.pop("01")
            with self.subTest(key=key), self.assertRaises(ValueError):
                prepare.build(self.splits, contracts)
        self.splits["test"][0]["task_type"] = "design"
        with self.assertRaises(ValueError):
            prepare.build(self.splits, self.contracts)
        with self.assertRaises(ValueError):
            prepare.build(self.splits, {})

    def test_sibling_code_and_private_workspace(self):
        self.assertEqual(CODE, REPO / "training/agent/benchmark")
        self.assertEqual(Path(prepare.release.__file__).resolve(), CODE.parent / "sft/release.py")
        with patch.dict("os.environ", TEST_ROOT=""):
            self.assertEqual(private_root("TEST_ROOT", "sft-data"), REPO.parent / "sft-data")

    def test_private_root_cannot_be_inside_checkout(self):
        env = patch.dict("os.environ", TEST_ROOT=str(REPO / "tmp"))
        with env, self.assertRaisesRegex(ValueError, "outside"):
            private_root("TEST_ROOT", "ignored")


class HistoryTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        current = root / "sft-data"
        (current / "audit").mkdir(parents=True)
        (current / "audit/checks.json").write_text(json.dumps({"dataset": prepare.release.DIGEST}))
        self.manifest = root / "runs/release.json"
        self.manifest.parent.mkdir()
        snapshot = root / "original"
        snapshot.mkdir()
        sums = {}
        for split, count in [("train", 350), ("validation", 55), ("test", 56)]:
            content = "".join(json.dumps(row(n)) + "\n" for n in range(1, count + 1)).encode()
            name = split + ".jsonl"
            sums[name] = hashlib.sha256(content).hexdigest()
            (snapshot / name).write_bytes(content + b'{"later": true}\n')
        self.manifest.write_text(json.dumps(sums))
        previous = prepare.data.digest(snapshot)
        self.archive = root / ".private/robotics-releases" / previous[:12] / "sft-data"
        self.archive.parent.mkdir(parents=True)
        snapshot.rename(self.archive)
        self.splits = {"test": [row(n) for n in range(1, 168)]}
        self.contracts = {f"{n:02}": f"Implement f{n}" for n in range(1, 17)}
        stack.enter_context(
            patch.multiple(
                prepare,
                ROOT=root,
                SFT=current,
                PREDECESSOR=previous,
                ORIGINAL_CONTRACTS=prepare.fingerprint(self.contracts),
            )
        )

    def test_preserves_historical_prompts_but_allows_answer_corrections(self):
        self.splits["test"][0]["messages"][1]["content"] = "corrected"
        self.splits["test"][56] = row("updated")
        prepare.check_history(self.splits, self.contracts)

    def test_original_cohort_includes_question_56_and_its_metadata(self):
        for key in ("messages", "split_group", "task_type"):
            changed = row(56)
            changed[key] = "design" if key == "task_type" else row("changed")[key]
            self.splits["test"][55] = changed
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "question 56"):
                prepare.check_history(self.splits, self.contracts)

    def test_checks_all_three_original_prefixes(self):
        sums = json.loads(self.manifest.read_text())
        for name in sums:
            self.manifest.write_text(json.dumps({**sums, name: "0" * 64}))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "prefix"):
                prepare.check_history(self.splits, self.contracts)

    def test_rejects_changed_snapshot_and_contract(self):
        with self.assertRaisesRegex(ValueError, "API contracts"):
            prepare.check_history(self.splits, {**self.contracts, "01": "different API"})
        (self.archive / "train.jsonl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "snapshot"):
            prepare.check_history(self.splits, self.contracts)

    def test_rejects_stale_current_audit(self):
        audit = prepare.SFT / "audit/checks.json"
        audit.write_text(json.dumps({"dataset": prepare.PREDECESSOR}))
        with self.assertRaisesRegex(ValueError, "dataset audit"):
            prepare.check_history(self.splits, self.contracts)
