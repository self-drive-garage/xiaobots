"""Verify both sides of the controller / candidate boundary without real inputs."""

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
