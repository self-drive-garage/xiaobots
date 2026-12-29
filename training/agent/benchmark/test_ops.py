"""Offline tests for model pins, evaluator isolation and reference calibration."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ops import stage, verify_code


class OperationsTest(unittest.TestCase):
    def test_manifests_pin_the_whole_checkpoint(self):
        for name in ("qwen", "flash"):
            spec = stage.manifest(name)
            self.assertEqual(sum(f["size"] for f in spec["files"]), spec["total_bytes"])
            self.assertRegex(spec["revision"], "^[a-f0-9]{40}$")
            for item in spec["files"]:
                width = {"sha256": 64, "git-blob-sha1": 40}[item["algorithm"]]
                self.assertRegex(item["digest"], f"^[a-f0-9]{{{width}}}$")

    def test_isolated_checker_uses_stdin_and_mounts_only_the_checker(self):
        with patch("ops.verify_code.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = b'{"id":"01", "status":"fail"}'
            key, result = verify_code.check(("01", "candidate text"))
        self.assertEqual((key, result["status"]), ("01", "fail"))
        cmd = run.call_args.args[0]
        self.assertEqual(run.call_args.kwargs["input"], b"candidate text")
        self.assertNotIn("candidate text", " ".join(cmd))
        self.assertEqual(cmd.count("--mount"), 1)
        self.assertTrue(cmd[cmd.index("--mount") + 1].endswith(",dst=/check.py,readonly"))
        for flag in ("--network=none", "--read-only", "--cap-drop=ALL", "--user=65534:65534"):
            self.assertIn(flag, cmd)

    def test_calibration_requires_every_contract_to_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            keys = {"01", "02"}
            self.assertFalse(verify_code.calibrated(folder, keys))
            path = folder / "reference-code.json"
            results = {"01": {"status": "pass"}}
            path.write_text(json.dumps(results))
            self.assertFalse(verify_code.calibrated(folder, keys))
            for status in ("fail", "review", "pass"):
                results["02"] = {"status": status}
                path.write_text(json.dumps(results))
                self.assertEqual(verify_code.calibrated(folder, keys), status == "pass")
