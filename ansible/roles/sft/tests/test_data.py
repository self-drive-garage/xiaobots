import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROLE / "files"))
import data


def ask(question="q", answer="a", **more):
    return {"incident": question, "messages": [{"role": "user", "content": question},
                                               {"role": "assistant", "content": answer}], **more}


class DataTest(unittest.TestCase):
    def setUp(self):
        self.tool_example = json.loads((ROLE / "examples/train.jsonl").read_text().splitlines()[1])

    def folder(self, **splits):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rows = {"train": [ask("one")], "validation": [ask("two")], "test": [ask("three")], **splits}
        for split, examples in rows.items():
            (folder / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in examples))
        return folder

    def refused(self, reason, **splits):
        with self.assertRaisesRegex(data.DataError, reason):
            data.load(self.folder(**splits))

    def test_the_published_examples_pass(self):
        splits = data.load(ROLE / "examples")
        self.assertEqual({s: len(r) for s, r in splits.items()}, {"train": 4, "validation": 2, "test": 2})
        self.assertTrue(any("tools" in row for row in splits["train"]))

    def test_an_incident_or_a_question_cannot_cross_splits(self):
        self.refused("same incident is already in train", test=[ask("other", incident="ONE ")])
        copied = {**ask("one", "another answer"), "incident": "new"}
        self.refused("same prompt is already in train", validation=[copied])

    def test_secrets_are_refused_without_printing_them(self):
        for secret in ("sk-" + "a1" * 12, "AKIA" + "A1" * 8, "password = 'correcthorse'", 'config: {"token": "abcdefgh1234"}',
                       "https://me:hunter22@host", "-----BEGIN OPENSSH PRIVATE KEY-----"):
            with self.subTest(secret), self.assertRaises(data.DataError) as caught:
                data.load(self.folder(train=[ask("one", f"use {secret}")]))
            self.assertIn("train.jsonl line 1", str(caught.exception))
            self.assertNotIn(secret, str(caught.exception))
        data.load(self.folder(train=[ask("one", 'password = "<removed>" and token = tokenizer.encode(x)')]))

    def test_messages_must_follow_the_chat_order(self):
        def broken(change):
            row = copy.deepcopy(self.tool_example)
            change(row["messages"])
            return row
        cases = {
            "does not answer an open tool call": lambda m: m[3].update(tool_call_id="call_9"),
            "expected tool": lambda m: m.pop(3),
            "expected assistant": lambda m: m.insert(2, {"role": "user", "content": "again"}),
            "last message must be a learned": lambda m: m.pop(),
            "not in tools": lambda m: m[2]["tool_calls"][0]["function"].update(name="rm"),
            "not valid JSON": lambda m: m[2]["tool_calls"][0]["function"].update(arguments="{"),
            "unknown keys": lambda m: m[1].update(image="reef.png"),
        }
        for reason, change in cases.items():
            with self.subTest(reason):
                self.refused(reason, train=[broken(change)])
        only_context = broken(lambda m: m[-1].update(learn=False))
        self.refused("last message must be a learned", train=[only_context])

    def test_reasoning_is_all_or_nothing(self):
        row = copy.deepcopy(self.tool_example)
        row["messages"][-1]["reasoning_content"] = "The error wraps."
        self.refused("either every learned message has reasoning_content or none does", train=[row])
        for message in row["messages"][:-1]:
            if message["role"] == "assistant":
                message["learn"] = False
        data.load(self.folder(train=[row]))

    def test_every_problem_is_reported_with_its_line(self):
        with self.assertRaises(data.DataError) as caught:
            data.load(self.folder(train=[ask("one"), ask("")], test=[{"messages": []}]))
        self.assertIn("train.jsonl line 2", str(caught.exception))
        self.assertIn("test.jsonl line 1", str(caught.exception))
        self.refused("test.jsonl has no examples", test=[])


if __name__ == "__main__":
    unittest.main()
