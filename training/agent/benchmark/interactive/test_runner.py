"""Exercise the CLI and resume boundaries without GPUs, Docker, HTTP or private assets."""
import contextlib
import fcntl
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import debugging
from .examples import cases
from .test_loop import Script, act, finish, repair


class Runner(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "run"
        self.suite = cases()
        self.args = ["--image", "sha256:" + "0"*64, "--model", "base", "flash", "--model", "adapter", "tuned"]
        self.connects = []
        for obj, name, fn in ((debugging.sandbox, "run_tests", self.check), (debugging, "Endpoint", self.connect),
                              (debugging, "read_key", lambda fd: "test-only-key")):
            swap = patch.object(obj, name, fn)
            swap.start()
            self.addCleanup(swap.stop)

    def cli(self, action, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            debugging.main([action, "--run", str(self.out), *args])

    def check(self, files, tests, **kwargs):
        self.assertFalse(kwargs["sudo"])
        part = "hidden" if kwargs["hidden"] else "public"
        case = next(c for c in self.suite if c[part] == tests)
        passed = files["solution.py"] == case["reference"]
        return dict(passed=passed, status="pass" if passed else "fail", output="")

    def connect(self, url, model, key):
        self.assertEqual((url, key), ("http://127.0.0.1:18104/v1", "test-only-key"))
        self.connects.append(model)
        events = [act(("list_files", {})), {"content": "depth_38172.csv"}]
        for case in self.suite:
            events.extend([finish] if model == "flash" else repair(case))
        client = Script(events)
        client.catalog = lambda: self.assertTrue(client.verify_stream_model)
        return client

    def collect(self, label):
        self.cli("collect", "--label", label, "--port", "18104")

    def test_replay_and_complete_cohort(self):
        self.cli("prepare", "--examples", *self.args)
        self.collect("base")
        with self.assertRaisesRegex(ValueError, "missing attempt"):
            self.cli("report")
        self.assertFalse((self.out / "report.json").exists())
        self.collect("adapter")
        for _ in range(2):
            self.cli("report")
            self.collect("adapter")
        self.assertEqual(self.connects, ["flash", "tuned"])
        data = debugging.read(self.out / "report.json")
        self.assertEqual(data["models"]["base"]["verified"], 0)
        self.assertEqual(data["models"]["adapter"]["verified"], 8)
        self.assertEqual(data["pairs"][0]["delta"], 1)
        self.assertIn("Public examples", (self.out / "report.md").read_text())
        for path in self.out.rglob("*.json"):
            self.assertNotIn("test-only-key", path.read_text())
        session = next((self.out / "base").glob("*.session.json"))
        session.write_text(session.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed score"):
            self.cli("report")

    def test_reject_input_drift(self):
        path = self.root / "suite.json"
        path.write_text(json.dumps(self.suite))
        self.cli("prepare", "--suite", str(path), "--sha256", debugging.digest(path), *self.args)
        with self.assertRaisesRegex(ValueError, "changed plan"):
            self.cli("prepare", "--examples", *self.args)
        path.write_text("[]")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.collect("base")
        self.assertFalse(self.connects)

    def test_reject_invalid_suite_before_any_execution(self):
        for field, value in (("id", "../out"), ("domain", "other"), ("id", self.suite[1]["id"]),
                             ("hidden", self.suite[0]["public"]), ("files", {"solution.py": "x"})):
            with self.subTest(field=field), self.assertRaises(ValueError):
                debugging.validate([dict(self.suite[0], **{field: value}), *self.suite[1:]])
        with self.assertRaises(ValueError):
            debugging.outside(debugging.CODE / "results")
        with self.assertRaisesRegex(ValueError, "unique labels"):
            self.cli("prepare", "--examples", *self.args, "--model", "base", "second")
        self.assertFalse((self.out / "plan.json").exists())

    def test_private_receipts_and_lock(self):
        self.cli("prepare", "--examples", *self.args)
        with (self.out / "preflight.json").open() as stream:
            self.assertEqual(len(json.load(stream)["checks"]), 32)
        with patch.object(fcntl, "flock", side_effect=BlockingIOError), self.assertRaises(BlockingIOError):
            self.collect("base")
        (self.out / "preflight.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "preflight"):
            self.collect("base")
        self.assertFalse(self.connects)

    def test_missing_completed_attempt_never_retries(self):
        self.cli("prepare", "--examples", *self.args)
        self.collect("base")
        path = next((self.out / "base").glob("*.score.json"))
        path.rename(path.with_suffix(".moved"))
        with self.assertRaisesRegex(ValueError, "missing attempt"):
            self.collect("base")
        self.assertEqual(self.connects, ["flash"])
