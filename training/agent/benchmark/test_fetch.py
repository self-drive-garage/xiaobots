"""Import only new records, verified retries and matching executable checks."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench import HOSTS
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
            "status": "complete", "prompt_sha256": "prompt",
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
        for bad in [self.row, dict(row, prompt_sha256="other")]:
            (self.stage / self.name).write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "existing attempt"):
                install(self.stage, self.run)
        (self.stage / self.name).write_text(json.dumps(row))
        install(self.stage, self.run)
        self.assertEqual(json.loads((self.run / self.name).read_text()), row)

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
