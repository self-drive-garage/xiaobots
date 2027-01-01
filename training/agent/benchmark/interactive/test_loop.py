"""Scripted tool conversations, tokenizer compatibility, resume and paired scoring."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from . import examples, loop
from .debug_report import compare
from .sandbox import SandboxError


def act(*items):
    return {"tool_calls": [{"id": "unusable-provider-id", "function":
                            {"name": k, "arguments": json.dumps(args)}} for k, args in items]}


read_source = ("read_file", {"path": "solution.py"})
read_log = ("read_file", {"path": "incident.csv"})
run = ("run_tests", {})
finish = {"content": "Repaired and tested."}


def write(src):
    return "write_solution", {"source": src}


def repair(case):
    return [act(read_source, read_log, run), act(write("pass"), run),
            act(write(case["reference"]), run), finish]


class Script:
    def __init__(self, events, tokenize=None):
        self.events = iter(events)
        self.tokenize = tokenize
        self.requests = []

    def request(self, messages, tools, cap, end):
        self.requests.append(json.dumps(messages))
        if self.tokenize:
            self.tokenize(messages, tools, cap)
        event = next(self.events)
        if isinstance(event, Exception):
            raise event
        return dict(event, reasoning_content="PRIVATE", reasoning="PRIVATE"), dict(
            input=500, generated=min(128, cap), finish="tool_calls" if "tool_calls" in event else "stop")


class Sessions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root / "case.json"
        self.case = examples.cases()[0]

    def run_fixture(self, files, tests, *, hidden, **kwargs):
        self.assertEqual(set(files), {"solution.py"})
        self.assertEqual(tests, self.case["hidden" if hidden else "public"])
        ok = files["solution.py"] == self.case["reference"]
        return dict(passed=ok, status="pass" if ok else "fail", output="SECRET" if hidden else "feedback")

    def episode(self, events):
        self.client = Script(events)
        return loop.episode(self.client, self.case, self.path, {"job": 1}, self.run_fixture)

    def test_revision_and_confidentiality(self):
        result = self.episode(repair(self.case))
        self.assertTrue(result["verified"] and result["revised"] and result["functional"])
        self.assertEqual((result["calls"], result["edits"]), (7, 2))
        self.assertIn("FAIL", self.client.requests[1])
        self.assertIn("PASS", self.client.requests[-1])
        for bad in ("PRIVATE", "SECRET", json.dumps(self.case["hidden"])[1:-1], "unusable-provider-id"):
            self.assertNotIn(bad, self.path.read_text())
            self.assertFalse(any(bad in body for body in self.client.requests))
        self.assertEqual(self.episode([]), result)
        with self.assertRaises(ValueError):
            loop.episode(None, self.case, self.path, {"job": 2}, None)

    def test_interrupted_sandbox_preserves_calls(self):
        client = Script(repair(self.case)[:1])
        with self.assertRaises(SandboxError):
            loop.episode(client, self.case, self.path, {"job": 1}, Mock(side_effect=SandboxError()))
        self.assertEqual(loop.read(self.path)["pending"][0]["function"]["name"], "run_tests")
        self.assertTrue(self.episode(repair(self.case)[1:])["verified"])
        self.assertEqual(len(self.client.requests), 3)

    def test_interrupted_final_grading_no_second_answer(self):
        def broken(files, code, hidden):
            if hidden:
                raise SandboxError()
            return self.run_fixture(files, code, hidden=hidden)
        with self.assertRaises(SandboxError):
            loop.episode(Script(repair(self.case)), self.case, self.path, {"job": 1}, broken)
        self.assertTrue(self.episode([])["verified"])

    def test_functional_only(self):
        events = [act(read_source, run, write(self.case["reference"]), run), finish]
        result = self.episode(events)
        self.assertTrue(result["functional"])
        self.assertFalse(result["verified"] or result["reproduced"])

    def test_last_edit_invalidates_retest(self):
        result = self.episode([act(read_source, run), act(write(self.case["reference"]), run),
                               act(write("pass")), finish])
        self.assertFalse(result["verified"] or result["functional"] or result["retested"])

    def test_missing_public_verification(self):
        result = self.episode([act(read_source, run), act(write(self.case["reference"])), finish])
        self.assertTrue(result["functional"])
        self.assertFalse(result["verified"] or result["retested"])

    def test_timeout_and_claims_are_first_attempts(self):
        for number, event in enumerate([TimeoutError(), finish, act(("read_file", {"path": "../hidden"})),
                                        act(*([run]*19)), act(("shell", {}))]):
            self.path = self.root / str(number)
            result = self.episode([event, finish])
            self.assertFalse(result["verified"] or result["functional"])
            self.assertEqual(self.episode([]), result)
            self.assertLessEqual(result["calls"], 18)

    def test_round_limit(self):
        result = self.episode([act(read_log)] * 11)
        self.assertEqual((result["status"], result["calls"]), ("tool_limit", 10))

    @unittest.skipUnless(os.getenv("FLASH_TEKKEN"), "native tokenizer required")
    def test_native_tokenizer(self):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        tokenizer = MistralTokenizer.from_file(os.environ["FLASH_TEKKEN"])
        def encode(messages, tools, cap):
            opts = {"messages": messages, "reasoning_effort": "low"}
            if tools:
                opts.update(tools=tools, tool_choice="auto")
            request = ChatCompletionRequest.from_openai(**opts)
            tokens = tokenizer.encode_chat_completion(request).tokens
            self.assertLess(len(tokens) + cap, loop.LIMITS["context"])
        for self.case in examples.cases():
            client = Script(repair(self.case), encode)
            loop.episode(client, self.case, self.root / self.case["id"], {}, self.run_fixture)
        loop.episode(Script([act(read_log)] * 10 + [finish], encode),
                     self.case, self.root / "closed", {}, self.run_fixture)

    def test_paired_gains_and_regressions(self):
        domains = {str(i): [2*i, 2*i+1] for i in range(4)}
        a = {i: dict(verified=(i == 1)) for i in range(8)}
        b = {i: dict(verified=(i == 0)) for i in range(8)}
        result = compare(a, b, domains)
        self.assertEqual(result, dict(delta=0, low=-.25, high=.25, gains=[0], losses=[1]))
