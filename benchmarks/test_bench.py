"""Exercise the benchmark client with local fixtures and a simulated stream."""

import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import bench
from review import load_case, operate, review


class Replay:
    def __init__(self, parallel):
        self.parallel = parallel
        self.requests = []

    def request(self, messages, tools, limit, end):
        self.requests.append((bool(tools), limit))
        message = {"role": "assistant", "content": "final"}
        if tools:
            call = {"name": "read_file", "arguments": '{"path":"sample.txt"}'}
            message["tool_calls"] = [{"function": call, "id": str(i)} for i in range(self.parallel)]
        return message, {"generated": 80, "input": 130, "finish": "tool_calls" if tools else "stop"}


class ClientTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(bench, "ROOT", self.root))
        self.questions = self.root / "knowledge/questions.json"
        self.questions.parent.mkdir()

    def test_numeric_order_and_calibration_isolation(self):
        prompts = {f"{n:02}": f"Question {n}" for n in range(167, 0, -1)}
        prompts.update({f"v{n}": "Calibration" for n in (30, 32, 33)})
        self.questions.write_text(json.dumps(prompts))
        ids = [f"{n:02}" for n in range(1, 168)]
        self.assertEqual(bench.knowledge_ids(), ids)
        self.assertEqual(bench.work_items("knowledge"), [("knowledge", k) for k in ids])
        self.assertEqual(len(bench.work_items("all")), 177)
        pilot = bench.work_items("pilot")
        self.assertEqual(len(pilot), 4)
        self.assertTrue(set(pilot).isdisjoint(bench.work_items("all")))

    def test_rejects_stale_and_malformed_exports(self):
        for keys in (range(1, 57), range(2, 169)):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                self.questions.write_text(json.dumps({f"{n:02}": "example" for n in keys}))
                bench.work_items("knowledge")

    def test_question_only_and_completed_record_is_never_repeated(self):
        self.questions.write_text(json.dumps({"01": "What is two plus two?"}))
        client = Mock(model="example", port=1)
        client.request.return_value = (
            {"content": "4"},
            {"finish": "stop", "generated": 1, "stream_s": 0.1},
        )
        with redirect_stdout(io.StringIO()):
            status = bench.run(client, self.root, "knowledge", "01", 1)
            bench.run(client, self.root, "knowledge", "01", 1)
        self.assertEqual(status, "complete")
        client.request.assert_called_once()
        messages, tools, *_ = client.request.call_args.args
        self.assertIsNone(tools)
        self.assertEqual(messages, [{"role": "user", "content": "What is two plus two?"}])
        out = self.root / "knowledge-01.json"
        self.assertEqual(json.loads(out.read_text())["answer"], "4")
        self.assertFalse(out.with_suffix(".partial").exists())

    def test_file_tools_are_limited_to_immutable_input_snapshot(self):
        folder = self.root / "input"
        folder.mkdir()
        (folder / "TASK.md").write_text("Review this sample")
        (folder / "sample.txt").write_text("alpha\nbeta\n")
        (self.root / "rubric.json").write_text("{}")
        task, files = load_case(folder)
        (folder / "sample.txt").write_text("edited later")
        self.assertEqual(task, "Review this sample")
        self.assertEqual(operate(files, "list_files", {}), "sample.txt")
        self.assertEqual(operate(files, "search", {"query": "BETA"}), "sample.txt:2: beta")
        self.assertEqual(
            operate(files, "read_file", {"path": "sample.txt", "start_line": 2}), "2: beta"
        )
        for name in (
            "TASK.md",
            "../rubric.json",
            str(self.root / "rubric.json"),
            "../other/sample.txt",
        ):
            self.assertEqual(operate(files, "read_file", {"path": name}), "No such file")
        with self.assertRaises(TypeError):
            files["new.txt"] = "invalid"
        (folder / "escape").symlink_to(self.root / "rubric.json")
        with self.assertRaises(ValueError):
            load_case(folder)

    def test_tool_budget_and_final_answer_slot(self):
        for parallel, rounds in [(1, 6), (5, 4)]:
            with self.subTest(parallel=parallel):
                client = Replay(parallel)
                record = {"rounds": []}
                review(client, "Read the file", {"sample.txt": "sample"}, 100, record, lambda: None)
                self.assertEqual(record["operations"], min(parallel * rounds, 18))
                self.assertEqual(len(client.requests), rounds + 1)
                self.assertEqual(client.requests[-1], (False, 8192))
                self.assertEqual(record["status"], "complete")

    def test_stream_reassembles_split_tool_arguments(self):
        parts = [
            {"reasoning": "intermediate"},
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "abc",
                        "function": {"name": "read_file", "arguments": '{"path":'},
                    }
                ]
            },
            {"tool_calls": [{"index": 0, "function": {"arguments": '"example"}'}}]},
        ]
        chunks = [
            {"choices": [{"delta": part, "finish_reason": "tool_calls" if i == 2 else None}]}
            for i, part in enumerate(parts)
        ]
        chunks.append({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 10}})
        with patch("http.client.HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.__iter__.return_value = [
                ("data: " + json.dumps(chunk) + "\n").encode() for chunk in chunks
            ] + [b"data: [DONE]\n"]
            msg, stats = bench.Client("qwen", "example").request([], [], 2048, float("inf"))
        (call,) = msg["tool_calls"]
        self.assertEqual(call["id"], "abc")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "example"})
        self.assertNotIn("intermediate", str(stats))
        self.assertEqual(stats["generated"], 10)


if __name__ == "__main__":
    unittest.main()
