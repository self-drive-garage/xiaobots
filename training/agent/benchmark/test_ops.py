"""Offline tests for model pins, evaluator isolation and reference calibration."""

import json
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ops import reference, stage, verify_code
import code_checks


class OperationsTest(unittest.TestCase):
    def test_reference_rejects_exports_that_differ_from_pinned_release(self):
        row = {
            "task_type": "implementation", "split_group": "group",
            "messages": [{"content": "prompt"}, {"content": "answer"}],
        }
        splits = {"test": [row] * 167, "validation": [row] * 33}
        contracts = {f"{i:02}": "contract" for i in range(1, 17)}
        exports = reference.build(splits, contracts)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            reference, "ROOT", Path(tmp)
        ), patch.object(reference.release, "load_verified", return_value=splits):
            folder = Path(tmp) / "knowledge"
            folder.mkdir()
            for name, data in dict(exports, contracts=contracts).items():
                (folder / f"{name}.json").write_text(json.dumps(data))
            self.assertEqual(reference.references()["answers"], dict.fromkeys(contracts, "answer"))
            for name in ("questions", "index"):
                path = folder / f"{name}.json"
                path.write_text("{}")
                with self.assertRaisesRegex(ValueError, "Stale benchmark export"):
                    reference.references()
                path.write_text(json.dumps(exports[name]))

    def test_manifests_pin_the_whole_checkpoint(self):
        for name in ("qwen", "flash"):
            spec = stage.manifest(name)
            self.assertEqual(sum(f["size"] for f in spec["files"]), spec["total_bytes"])
            self.assertRegex(spec["revision"], "^[a-f0-9]{40}$")
            for item in spec["files"]:
                width = {"sha256": 64, "git-blob-sha1": 40}[item["algorithm"]]
                self.assertRegex(item["digest"], f"^[a-f0-9]{{{width}}}$")

    def test_isolated_checker_uses_stdin_and_mounts_only_the_checker(self):
        with patch("ops.verify_code.bounded_run") as run:
            run.return_value = (0, b'{"id":"01", "status":"fail", "passed":0, "total":1}')
            key, result = verify_code.check(("01", "candidate text"))
        self.assertEqual((key, result["status"]), ("01", "fail"))
        cmd = run.call_args.args[0]
        self.assertEqual(run.call_args.args[1], b"candidate text")
        self.assertNotIn("candidate text", " ".join(cmd))
        self.assertEqual(cmd.count("--mount"), 1)
        self.assertTrue(cmd[cmd.index("--mount") + 1].endswith(",dst=/check.py,readonly"))
        for flag in ("--network=none", "--read-only", "--cap-drop=ALL", "--user=65534:65534"):
            self.assertIn(flag, cmd)

    def test_bad_results_are_isolated_and_cpu_limits_are_failures(self):
        for code in (-9, -signal.SIGXCPU, 124, 137, 128 + signal.SIGXCPU):
            with self.subTest(code=code), patch("ops.verify_code.bounded_run", return_value=(code, b"")):
                self.assertEqual(verify_code.check(("01", "text"))[1]["status"], "fail")
        for code, output in (
            (125, b""), (0, b"incomplete"), (0, b"null"),
            (0, b'{"id":"02","status":"pass","passed":1,"total":1}'),
            (0, b'{"id":"01","status":"pass","passed":0,"total":1}'),
            (0, b'{"id":"01","status":"pass","passed":1,"total":1,"errors":[]}'),
            (0, b'{"id":"01","status":"pass","passed":1,"total":1,"other":[{}]}'),
        ):
            with self.subTest(code=code, output=output), patch(
                "ops.verify_code.bounded_run", return_value=(code, output)
            ):
                self.assertEqual(verify_code.check(("01", "text"))[1]["status"], "review")

    def test_cleanup_timeout_does_not_escape(self):
        with patch("ops.verify_code.bounded_run", side_effect=TimeoutError), patch(
            "ops.verify_code.subprocess.run", side_effect=subprocess.TimeoutExpired("cleanup", 15)
        ):
            key, result = verify_code.check(("01", "text"))
        self.assertEqual((key, result["status"]), ("01", "review"))
        self.assertIn("cleanup unconfirmed", result["reason"])

    def test_bound_both_streams_and_time_while_feeding_input(self):
        # Only synthetic local pipe fixtures. No candidate code or Docker here.
        cmd = [sys.executable, "-IB", "-c"]
        result = verify_code.bounded_run(
            cmd + ["import sys; print(len(sys.stdin.read()))"], b"x" * 200000
        )
        self.assertEqual(result, (0, b"200000\n"))
        for fd in (1, 2):
            with self.subTest(fd=fd), self.assertRaises(OverflowError):
                verify_code.bounded_run(
                    cmd + [f"import os; os.write({fd}, b'x' * 100000)"], b"x" * 200000
                )
        with self.assertRaises(TimeoutError):
            verify_code.bounded_run(cmd + ["import time; time.sleep(3)"], b"", timeout=0.1)

    def test_reference_batch_preserves_other_results_after_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            checker = folder / "checker"
            checker.write_text("fake checker")
            contracts = {"01": "a", "02": "b"}
            config = code_checks.configuration(folder, contracts, checker)
            source = {"dataset": "a" * 64, "answers": contracts}
            with self.assertRaisesRegex(ValueError, "Missing"):
                code_checks.calibration(folder, config, contracts.keys())

            def fake(cmd, data):
                if data == b"a":
                    return 0, b'{"id":"01","status":"pass","passed":1,"total":1}'
                return 0, b"malformed"

            with patch.object(verify_code, "CHECKER", checker), patch.object(
                verify_code, "bounded_run", side_effect=fake
            ):
                verify_code.evaluate(folder, "reference", contracts, config, source)
            saved = json.loads((folder / "reference-code.json").read_text())["results"]
            self.assertEqual(saved["01"]["status"], "pass")
            self.assertEqual(saved["02"]["status"], "review")
            with self.assertRaisesRegex(ValueError, "failed reference"):
                code_checks.calibration(folder, config, contracts.keys())
