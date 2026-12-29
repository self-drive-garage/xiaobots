"""Import only new records, verified retries and matching executable checks."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench import HOSTS, sha
from code_checks import submission
from ops.fetch import install


class FetchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.stage, self.run = root / "stage", root / "trial"
        self.model = HOSTS["flash"][1]
        self.row = {
            "id": "knowledge-01", "model": self.model, "answer": "first",
            "status": "complete", "prompt_sha256": sha("prompt"),
        }
        for folder in (self.stage, self.run):
            (folder / "flash").mkdir(parents=True)
        self.name = Path("flash/knowledge-01.json")

    def test_reject_conflict_before_publishing_other_files(self):
        (self.run / self.name).write_text(json.dumps(self.row))
        (self.stage / self.name).write_text(json.dumps(dict(self.row, answer="changed")))
        earlier = self.stage / "flash/engineering-01.json"
        earlier.write_text(json.dumps(dict(self.row, id="engineering-01")))
        with self.assertRaisesRegex(ValueError, "existing attempt"):
            install(self.stage, self.run)
        self.assertFalse((self.run / "flash/engineering-01.json").exists())
        self.assertEqual(json.loads((self.run / self.name).read_text()), self.row)

    def test_only_an_archived_error_on_the_same_prompt_allows_a_retry(self):
        error = dict(self.row, status="error", answer="")
        (self.run / self.name).write_text(json.dumps(error))
        row = dict(self.row, prior_errors=[error])
        for bad in [self.row, dict(row, prompt_sha256=sha("other"))]:
            (self.stage / self.name).write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "existing attempt"):
                install(self.stage, self.run)
        (self.stage / self.name).write_text(json.dumps(row))
        install(self.stage, self.run)
        self.assertEqual(json.loads((self.run / self.name).read_text()), row)

    def test_reject_invalid_status_on_new_attempt_and_retry(self):
        error = dict(self.row, status="error", answer="")
        for prior in ([], [error]):
            if prior:
                (self.run / self.name).write_text(json.dumps(error))
            for state in ("pending", "unknown"):
                row = dict(self.row, status=state, prior_errors=prior)
                (self.stage / self.name).write_text(json.dumps(row))
                with self.assertRaisesRegex(ValueError, "Invalid response"):
                    install(self.stage, self.run)

    @patch("ops.fetch.CONTRACT_COUNT", 2)
    def test_frozen_checks_allow_incremental_results_only_for_unblinded_answers(self):
        (self.run / "key.json").write_text('{"flash/knowledge-01":["label","checksum"]}')
        batch = {
            "configuration": {"run": self.run.name}, "model": self.model,
            "inputs": {}, "results": {},
        }
        for key in ("01", "02"):
            row = dict(self.row, id=f"knowledge-{key}")
            (self.run / f"flash/knowledge-{key}.json").write_text(json.dumps(row))
            batch["inputs"][key] = submission(row)
            batch["results"][key] = {"id": key, "status": "pass", "passed": 2, "total": 2}
        dest = self.run / "flash-code.json"
        dest.write_text(json.dumps(batch))
        (self.run / "reference-code.json").write_text(json.dumps(batch))
        for key in ("02", "01"):
            changed = dict(batch["results"][key], status="fail", passed=0)
            batch["results"][key] = changed
            (self.stage / dest.name).write_text(json.dumps(batch))
            if key == "02":
                install(self.stage, self.run)
                self.assertEqual(json.loads(dest.read_text()), batch)
            else:
                with self.assertRaisesRegex(ValueError, "blinded"):
                    install(self.stage, self.run)
                self.assertEqual(json.loads(dest.read_text())["results"]["01"]["status"], "pass")
        (self.stage / dest.name).rename(self.stage / "reference-code.json")
        with self.assertRaisesRegex(ValueError, "blinded"):
            install(self.stage, self.run)

    @patch("ops.fetch.CONTRACT_COUNT", 1)
    def test_code_refresh_must_match_frozen_submission(self):
        (self.run / self.name).write_text(json.dumps(self.row))
        code = self.stage / "flash-code.json"
        batch = {
            "configuration": {"run": self.run.name}, "model": self.model,
            "inputs": {"01": submission(dict(self.row, status="timeout"))},
        }
        code.write_text(json.dumps(batch))
        with self.assertRaisesRegex(ValueError, "invalid executable"):
            install(self.stage, self.run)
        batch["results"] = {"01": {"id": "01", "status": "pass", "passed": 2, "total": 2}}
        code.write_text(json.dumps(batch))
        with self.assertRaisesRegex(ValueError, "Stale executable"):
            install(self.stage, self.run)
        batch["inputs"]["01"] = submission(self.row)
        code.write_text(json.dumps(batch))
        install(self.stage, self.run)
        self.assertEqual(json.loads((self.run / code.name).read_text()), batch)
