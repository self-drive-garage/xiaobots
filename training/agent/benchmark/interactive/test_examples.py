"""Local checks for the trusted, public fixtures in examples.py."""
from collections import Counter
import csv
import io
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from .examples import cases


def _check(source, script):
    # Execute only the bundled smoke examples here. Agent patches use the sandbox.
    module = ModuleType("solution")
    with patch.dict(sys.modules, solution=module):
        exec(compile(source, "solution.py", "exec"), vars(module))
        exec(compile(script, "checks.py", "exec"), {})


class PublicExamples(unittest.TestCase):
    def test_case_contract(self):
        suite = cases()
        self.assertEqual(Counter(c["domain"] for c in suite), {
            "world-model": 2, "learning": 2,
            "perception-estimation": 2, "control-evaluation": 2,
        })
        self.assertEqual(len({c["id"] for c in suite}), 8)
        for c in suite:
            with self.subTest(case=c["id"]):
                self.assertRegex(c["id"], r"^[a-z]+(?:-[a-z]+)*$")
                self.assertEqual(set(c), {
                    "id", "domain", "task", "files", "public", "hidden", "reference",
                })
                self.assertEqual(set(c["files"]), {"solution.py", "interface.md", "incident.csv"})
                rows = list(csv.reader(io.StringIO(c["files"]["incident.csv"])))
                self.assertGreaterEqual(len(rows), 3)
                self.assertTrue(all(len(row) == len(rows[0]) for row in rows))
                self.assertNotEqual(c["public"], c["hidden"])
                for key in ("public", "hidden", "reference"):
                    self.assertNotIn(c[key], "\n".join(c["files"].values()))
        suite[0]["files"]["solution.py"] = "changed"
        self.assertNotEqual(cases()[0]["files"]["solution.py"], "changed")

    def test_reproducers_and_reference_fixes(self):
        for c in cases():
            for key in ("public", "hidden"):
                with self.subTest(case=c["id"], checks=key):
                    with self.assertRaises(AssertionError):
                        _check(c["files"]["solution.py"], c[key])
                    _check(c["reference"], c[key])
