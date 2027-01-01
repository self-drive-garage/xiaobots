"""Rates, paired statistics and the viewer of the image benchmark, on hand-made result rows."""

import csv
import json
import math
import re
import tempfile
import unittest
from itertools import product
from pathlib import Path

import vision_report as report


def result(uid, verdict, *, model="a", condition="full", group=None, image=False, needs=False, basis="auto only",
           **tags):
    row = {"model": model, "condition": condition, "id": uid, "split": "test", "split_group": group or uid,
           "track": "knowledge", "task_type": "concept", "domain": "evaluation", "eval_kind": "transfer-instance",
           "answer_type": "number", "has_image": "yes" if image else "no",
           "needs_image": ("yes" if needs else "no") if image else "-", "image_kinds": "plot" if image else "-",
           "status": "missing" if verdict == "missing" else "complete", "auto": verdict, "key_points": "not judged",
           "must_not": "none", "verdict": verdict, "basis": basis, "judged_by": "", "detail": ""}
    row.update(tags)
    return row


class RateTest(unittest.TestCase):
    def test_by_row_and_by_group(self):
        rows = [result("a1", "pass", group="a"), result("a2", "pass", group="a"), result("a3", "fail", group="a"),
                result("a4", "pass", group="a"), result("b1", "fail", group="b"), result("c1", "pass", group="c")]
        rate = report.rate(rows)
        self.assertEqual((rate["rows"], rate["passed"], rate["groups"]), (6, 4, 3))
        self.assertAlmostEqual(rate["row_rate"], 4 / 6)
        # Mean of the group means: (3/4 + 0 + 1) / 3. A large group does not outweigh a small one.
        self.assertAlmostEqual(rate["group_rate"], (0.75 + 0 + 1) / 3)
        whole = report.rate(rows[:2])
        self.assertEqual((whole["row_rate"], whole["group_rate"]), (1.0, 1.0))
        self.assertIs(type(whole["group_rate"]), float)

    def test_ungraded_and_missing_rows_are_counted_apart(self):
        rows = [result("r1", "pass"), result("r2", "fail", basis="judgement"), result("r3", "not graded", basis="none"),
                result("r4", "not graded (code)", basis="none"), result("r5", "missing", basis="")]
        self.assertEqual(report.rate(rows), {"rows": 2, "passed": 1, "row_rate": 0.5, "groups": 2, "group_rate": 0.5,
                                             "auto_only": 1, "not_graded": 2, "missing": 1})
        empty = report.rate([result("r3", "not graded", basis="none")])
        self.assertEqual((empty["rows"], empty["row_rate"], empty["group_rate"]), (0, None, None))

    def test_breakdown_by_every_tag(self):
        rows = [result("r1", "pass", track="knowledge", answer_type="number", image=True, needs=True),
                result("r2", "fail", track="debugging", answer_type="choice", image=True),
                result("r3", "pass", track="debugging", answer_type="choice", domain="training")]
        parts = report.breakdown(rows)
        self.assertEqual(set(parts["by"]), {"split", "track", "task_type", "domain", "eval_kind", "answer_type",
                                            "has_image", "needs_image", "image_kinds"})
        self.assertEqual(parts["overall"]["passed"], 2)
        self.assertEqual({k: v["passed"] for k, v in parts["by"]["track"].items()}, {"debugging": 1, "knowledge": 1})
        self.assertEqual({k: v["rows"] for k, v in parts["by"]["has_image"].items()}, {"no": 1, "yes": 2})
        self.assertEqual({k: v["row_rate"] for k, v in parts["by"]["needs_image"].items()},
                         {"-": 1.0, "no": 0.0, "yes": 1.0})
        self.assertEqual(parts["by"]["domain"]["training"]["rows"], 1)


class PairedTest(unittest.TestCase):
    def test_exact_mcnemar(self):
        self.assertEqual(report.mcnemar(0, 0), 1.0)
        self.assertEqual(report.mcnemar(5, 0), 2 / 32)
        self.assertEqual(report.mcnemar(0, 5), 2 / 32)
        self.assertEqual(report.mcnemar(1, 9), 2 * 11 / 1024)
        self.assertEqual(report.mcnemar(3, 3), 1.0)
        self.assertEqual(report.mcnemar(2, 3), 1.0)
        # Against the binomial sum written out, and for counts beyond floating point factorials.
        for first, second in product(range(8), repeat=2):
            total, low = first + second, min(first, second)
            tail = sum(math.comb(total, k) * 0.5 ** total for k in range(low + 1))
            self.assertAlmostEqual(report.mcnemar(first, second), min(1.0, 2 * tail))
        self.assertLess(report.mcnemar(900, 1100), 1e-5)
        self.assertGreater(report.mcnemar(1000, 1001), 0.9)

    def test_bootstrap_is_fixed_by_its_seed(self):
        values = [1.0, 0.0, 0.5, 1.0, -1.0, 0.0, 1.0, 0.5, 0.0, 1.0]
        first = report.bootstrap(values, seed=7)
        self.assertEqual(first, report.bootstrap(values, seed=7))
        self.assertNotEqual(first, report.bootstrap(values, seed=8))
        self.assertEqual((first["groups"], first["samples"], first["seed"]), (10, 2000, 7))
        self.assertLess(first["low"], sum(values) / len(values))
        self.assertGreater(first["high"], sum(values) / len(values))
        self.assertTrue(-1.0 <= first["low"] < first["high"] <= 1.0)
        # More groups with the same spread give a narrower interval.
        wide = report.bootstrap(values[:5], seed=7)
        narrow = report.bootstrap(values * 20, seed=7)
        self.assertLess(narrow["high"] - narrow["low"], wide["high"] - wide["low"])
        same = report.bootstrap([0.25] * 6)
        self.assertEqual((same["low"], same["high"]), (0.25, 0.25))
        self.assertEqual(report.bootstrap([]), {"low": None, "high": None, "groups": 0, "samples": 2000, "seed": 1})

    def test_paired_rows(self):
        first = {f"r{n}": result(f"r{n}", v, group=g) for n, (v, g) in enumerate([
            ("pass", "a"), ("fail", "a"), ("fail", "b"), ("fail", "c"), ("pass", "c"), ("not graded", "d")])}
        second = {f"r{n}": result(f"r{n}", v, group=g, model="b") for n, (v, g) in enumerate([
            ("pass", "a"), ("pass", "a"), ("pass", "b"), ("fail", "c"), ("fail", "c"), ("pass", "d"), ("pass", "e")])}
        pair = report.paired(first, second, seed=3)
        # Row 5 was not graded for the first model and row 6 has no partner: neither is a pair.
        self.assertEqual({k: pair[k] for k in ("rows", "groups", "both", "only_first", "only_second", "neither")},
                         {"rows": 5, "groups": 3, "both": 1, "only_first": 1, "only_second": 2, "neither": 1})
        self.assertEqual(pair["mcnemar_p"], 1.0)
        self.assertAlmostEqual(pair["first"], 2 / 5)
        self.assertAlmostEqual(pair["second"], 3 / 5)
        self.assertAlmostEqual(pair["row_difference"], 1 / 5)
        # Per group: a +0.5, b +1, c -0.5.
        self.assertAlmostEqual(pair["group_difference"], 1 / 3)
        self.assertEqual(pair["bootstrap"], report.bootstrap([0.5, 1.0, -0.5], 3))
        self.assertEqual(report.paired({}, second)["rows"], 0)
        self.assertEqual(report.paired({}, second)["mcnemar_p"], 1.0)
        self.assertIsNone(report.paired({}, second)["row_difference"])


def conditions(uid, full, none, shuffled, **kw):
    rows = [result(uid, full, image=True, **kw), result(uid, none, condition="no_image", image=True, **kw)]
    return rows + ([result(uid, shuffled, condition="shuffled", image=True, **kw)] if shuffled else [])


class VisualTest(unittest.TestCase):
    def test_gain_and_grounding(self):
        rows = (conditions("r1", "pass", "fail", "fail", needs=True)
                + conditions("r2", "pass", "pass", "fail", needs=True)
                + conditions("r3", "pass", "pass", "pass") + conditions("r4", "fail", "fail", None)
                + [result("text", "pass")])
        visual = report.visual(rows)
        gain, grounding = visual["images"]["visual_gain"], visual["images"]["grounding"]
        self.assertEqual((gain["rows"], gain["full"], gain["no_image"]), (4, 0.75, 0.5))
        self.assertAlmostEqual(gain["row_difference"], 0.25)
        # The row without a shuffle partner is left out of grounding, on both sides.
        self.assertEqual((grounding["rows"], grounding["full"]), (3, 1.0))
        self.assertAlmostEqual(grounding["shuffled"], 1 / 3)
        self.assertAlmostEqual(grounding["row_difference"], 2 / 3)
        needed = visual["needs_image"]
        self.assertEqual((needed["visual_gain"]["rows"], needed["visual_gain"]["row_difference"]), (2, 0.5))
        self.assertEqual(needed["grounding"]["row_difference"], 1.0)

    def test_a_model_that_ignores_pictures_scores_zero(self):
        rows = [r for n in range(6) for r in conditions(f"r{n}", *(["pass" if n % 2 else "fail"] * 3), needs=True)]
        visual = report.visual(rows)
        for scope in ("images", "needs_image"):
            for measure in ("visual_gain", "grounding"):
                self.assertEqual(visual[scope][measure]["row_difference"], 0.0)
                self.assertEqual(visual[scope][measure]["group_difference"], 0.0)

    def test_ungraded_sides_do_not_count(self):
        rows = conditions("r1", "pass", "not graded", "fail") + conditions("r2", "missing", "fail", "fail")
        visual = report.visual(rows)["images"]
        self.assertEqual((visual["visual_gain"]["rows"], visual["visual_gain"]["row_difference"]), (0, None))
        self.assertEqual((visual["grounding"]["rows"], visual["grounding"]["row_difference"]), (1, 1.0))
        self.assertEqual(report.visual([result("text", "pass")])["images"]["visual_gain"]["rows"], 0)


def trial():
    results = []
    for model, good in (("base", False), ("tuned", True)):
        for n in range(4):
            uid = f"r{n}"
            results += conditions(uid, "pass" if good or n == 0 else "fail", "fail", "fail", model=model, needs=True,
                                  group=f"g{n // 2}")
        results.append(result("text", "pass", model=model))
        results.append(result("essay", "not graded", model=model, basis="none", answer_type="points"))
    cases = [{"id": "r0", "system": None, "question": "How deep? <b>bold</b> </script><script>alert(1)</script>",
              "images": ["media/one.png"], "reference": "3.12 m", "answer_type": "number", "key_points": ["subtracts"],
              "must_not": [], "image_facts": ["the title"],
              "answers": [{"model": "tuned", "condition": "shuffled", "status": "complete", "auto": "fail",
                           "key_points": "not judged", "must_not": "none", "verdict": "fail", "basis": "auto only",
                           "judged_by": "", "detail": "", "answer": "5 m <img src=x onerror=alert(1)>",
                           "images": ["media/two.png"]}]}]
    pictures = {"media/one.png": "data:image/png;base64,AAAA", "media/two.png": "data:image/png;base64,BBBB"}
    info = {"dry_run": False, "manifest": "f" * 64, "split": "test", "seed": 1, "models": {"base": "b", "tuned": "t"}}
    return results, cases, pictures, info


class SummaryTest(unittest.TestCase):
    def test_summary(self):
        results, _, _, info = trial()
        summary = report.summarize(results, info)
        self.assertEqual(list(summary)[:5], ["dry_run", "manifest", "split", "seed", "models"])
        self.assertEqual(set(summary["rates"]), {"base", "tuned"})
        self.assertEqual(set(summary["rates"]["base"]), {"full", "no_image", "shuffled"})
        self.assertEqual(summary["statuses"]["base"], {"complete": 14})
        base, tuned = (summary["rates"][m]["full"]["overall"] for m in ("base", "tuned"))
        self.assertEqual((base["passed"], base["rows"], base["not_graded"]), (2, 5, 1))
        self.assertEqual((tuned["passed"], tuned["rows"]), (5, 5))
        self.assertEqual(summary["visual"]["tuned"]["needs_image"]["visual_gain"]["row_difference"], 1.0)
        self.assertEqual(summary["visual"]["base"]["needs_image"]["visual_gain"]["row_difference"], 0.25)
        pair = summary["paired"]["base vs tuned"]["full"]
        self.assertEqual((pair["rows"], pair["only_first"], pair["only_second"], pair["mcnemar_p"]), (5, 0, 3, 0.25))
        self.assertAlmostEqual(pair["row_difference"], 0.6)
        self.assertEqual(pair["bootstrap"]["groups"], 3)
        self.assertEqual(pair["bootstrap"]["seed"], 1)
        self.assertEqual(summary["paired"]["base vs tuned"]["no_image"]["only_second"], 0)
        self.assertTrue(summary["complete"])
        self.assertEqual(json.loads(json.dumps(summary)), summary)
        # One model alone can be scored. Three models give three pairs.
        alone = report.summarize([r for r in results if r["model"] == "base"], info)
        self.assertEqual(alone["paired"], {})
        third = [dict(r, model="other") for r in results if r["model"] == "base"]
        self.assertEqual(set(report.summarize(results + third, info)["paired"]),
                         {"base vs tuned", "base vs other", "tuned vs other"})
        self.assertFalse(report.summarize(results + [result("late", "missing", basis="")], info)["complete"])

    def test_files_are_written_into_the_folder_only(self):
        results, cases, pictures, info = trial()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "run"
            folder.mkdir()
            summary = report.write(folder, results, cases, pictures, info)
            self.assertEqual(sorted(p.name for p in Path(tmp).rglob("*")),
                             ["results.html", "run", "scores.csv", "summary.json"])
            self.assertEqual(json.loads((folder / "summary.json").read_text()), summary)
            with (folder / "scores.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(list(rows[0]), list(report.FIELDS))
            self.assertEqual(list(report.FIELDS[:14]), [
                "model", "condition", "id", "split", "split_group", "track", "task_type", "domain", "eval_kind",
                "answer_type", "has_image", "needs_image", "image_kinds", "status"])
            self.assertEqual(list(report.FIELDS[14:19]), ["auto", "key_points", "must_not", "verdict", "basis"])
            self.assertEqual(len(rows), len(results))
            self.assertEqual(len({(r["model"], r["condition"], r["id"]) for r in rows}), len(results))
            page = (folder / "results.html").read_text()
        self.assertEqual(page, report.page(summary, cases, pictures))

    def test_the_page_is_self_contained_and_escapes_what_models_wrote(self):
        results, cases, pictures, info = trial()
        page = report.page(report.summarize(results, info), cases, pictures)
        self.assertIn("data:image/png;base64,AAAA", page)
        self.assertIn("data:image/png;base64,BBBB", page)
        for outside in ("http://", "https://", "<link", "@import", "src=\"media/", "url("):
            self.assertNotIn(outside, page)
        self.assertEqual(len(re.findall(r"<script", page)), 1)
        self.assertEqual(len(re.findall(r"</script", page)), 1)
        self.assertNotIn("<img src=x", page)
        self.assertIn(r"\u003cimg src=x onerror=alert(1)>", page)
        self.assertIn("base vs tuned", page)
        self.assertIn("Did the model use the picture", page)
        self.assertIn("+60.0", page)
        self.assertNotIn("DRY RUN", page)
        self.assertNotIn("Incomplete", page)
        dry = report.page(report.summarize(results, dict(info, dry_run=True)), cases, pictures)
        self.assertIn("DRY RUN. No model was asked.", dry)
        self.assertIn("<h1>Dry run of the image benchmark</h1>", dry)
        late = report.page(report.summarize(results + [result("late", "missing", basis="")], info), cases, pictures)
        self.assertIn("Incomplete", late)
        # An answer that spells a marker of the page template stays an answer.
        cases[0]["answers"][0]["answer"] = "PICTURESHERE and CASESHERE"
        marked = report.page(report.summarize(results, info), cases, pictures)
        self.assertIn('"answer": "PICTURESHERE and CASESHERE"', marked)
        self.assertEqual(marked.count("data:image/png;base64,AAAA"), 1)
        # Model labels are data too.
        odd = report.page(report.summarize([dict(r, model="<i>x</i>") for r in results], info), cases, pictures)
        self.assertNotIn("<i>x</i>", odd.split("<h2>Inspect the answers</h2>")[0])


if __name__ == "__main__":
    unittest.main()
