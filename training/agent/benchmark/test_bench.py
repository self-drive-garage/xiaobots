"""Exercise the benchmark client with local fixtures and a simulated stream."""

import io
import json
import socket
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import bench
from ops import status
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

    def test_comparison_requires_distinct_served_models(self):
        hosts = bench.comparison_hosts("flash-01")
        self.assertEqual(list(hosts), ["flash", "flash-sft"])
        self.assertEqual(hosts["flash-sft"], (8000, "xiaobots/flash-sft-flash-01"))
        with self.assertRaises(ValueError):
            bench.comparison_hosts("../wrong")
        response = Mock(status=200)
        response.read.return_value = json.dumps({"data": [{"id": model} for _, model in hosts.values()]})
        with patch.dict(bench.HOSTS, hosts, clear=True), patch("bench.http.client.HTTPConnection") as conn:
            conn.return_value.getresponse.return_value = response
            with self.assertRaisesRegex(bench.ServiceError, "tuned alias"):
                bench.Client("flash", "dummy").catalog()
            bench.Client("flash-sft", "dummy").catalog()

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

    def test_empty_first_turn_closes_browsing_without_adjacent_user_messages(self):
        client = Mock()
        client.request.side_effect = [
            ({"content": ""}, {"generated": 4096, "input": 100, "finish": "length"}),
            ({"content": "answer"}, {"generated": 1, "input": 120, "finish": "stop"}),
        ]
        record = {"rounds": []}
        review(client, "Review this", {}, 100, record, lambda: None)
        messages, tools, cap, _ = client.request.call_args.args
        self.assertEqual([m["role"] for m in messages], ["user"])
        self.assertTrue(messages[0]["content"].startswith("Review this\n\nFile access is now closed"))
        self.assertEqual((tools, cap, record["status"]), (None, 8192, "complete"))

    def test_two_errors_interrupt_stalled_request_and_leave_unstarted_tasks_alone(self):
        self.questions.write_text(json.dumps({f"{i:02}": f"Prompt {i}" for i in range(1, 5)}))
        work = [("knowledge", f"{i:02}") for i in range(1, 5)]
        connected = threading.Event()
        release = threading.Event()

        def stall():
            conn, _ = listener.accept()
            with conn:
                conn.recv(4096)
                connected.set()
                release.wait(5)

        with socket.socket() as listener, redirect_stdout(io.StringIO()):
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            worker = threading.Thread(target=stall, daemon=True)
            worker.start()
            client = bench.Client("flash", "test")
            client.port = listener.getsockname()[1]
            request = client.request

            def fail_others(messages, *args):
                if messages[0]["content"] == "Prompt 1":
                    return request(messages, *args)
                if connected.wait(2):
                    raise bench.ServiceError("offline")
                raise TimeoutError()

            start = time.monotonic()
            try:
                with patch.object(client, "request", side_effect=fail_others):
                    self.assertEqual(bench.collect([client], self.root, work, 2, False), 2)
                self.assertLess(time.monotonic() - start, 3)
                saved = json.loads((self.root / "knowledge-01.json").read_text())
                self.assertEqual(saved["status"], "error")
                self.assertIn("batch cancelled", saved["error"])
                self.assertFalse((self.root / "knowledge-04.json").exists())
            finally:
                release.set()
                worker.join(1)

    def test_stream_reassembles_split_tool_arguments(self):
        parts = [
            {"reasoning": "intermediate"},
            {
                "tool_calls": [
                    {
                        "index": 1,
                        "id": "def",
                        "function": {"name": "list_files", "arguments": "{}"},
                    },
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
            response.readline.side_effect = [
                ("data: " + json.dumps(chunk) + "\n").encode() for chunk in chunks
            ] + [b"data: [DONE]\n"]
            msg, stats = bench.Client("qwen", "example").request([], [], 2048, float("inf"))
        call, second = msg["tool_calls"]
        self.assertEqual(second["id"], "def")
        self.assertEqual(call["id"], "abc")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "example"})
        self.assertNotIn("intermediate", str(stats))
        self.assertEqual(stats["generated"], 10)

    def test_partial_line_and_headers_cannot_extend_the_deadline(self):
        def drip(listener, prefix, stop):
            conn, _ = listener.accept()
            with conn:
                conn.recv(4096)
                try:
                    conn.sendall(prefix)
                    for _ in range(150):
                        if stop.wait(0.01):
                            return
                        conn.sendall(b"x")
                except OSError:
                    pass  # expected when the timer interrupts the client

        for prefix in (b"HTTP/1.1 200 OK\r\nX-Test: ", b"HTTP/1.0 200 OK\r\n\r\ndata: "):
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                stop = threading.Event()
                worker = threading.Thread(target=drip, args=(listener, prefix, stop), daemon=True)
                worker.start()
                client = bench.Client("flash", "test")
                client.port = listener.getsockname()[1]
                start = time.monotonic()
                try:
                    with self.assertRaises(TimeoutError):
                        client.request([], [], 1, start + 0.15)
                    self.assertLess(time.monotonic() - start, 1.0)
                finally:
                    stop.set()
                    worker.join(1)

    def test_ready_requires_resolved_attempts_and_counts_model_misses(self):
        argv = ["status", "--ready", "--model", "flash", "--suite", "knowledge"]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()):
            for state, code in [("error", 1), ("pending", 1), ("timeout", 0), ("complete", 0)]:
                with self.subTest(state=state), patch.object(
                    status, "progress", return_value=(1, status.Counter([state]))
                ):
                    self.assertEqual(status.main(), code)

    def test_only_errors_can_be_retried_and_history_survives(self):
        self.questions.write_text('{"01":"Prompt"}')
        client = Mock(model="example", port=1)
        client.request.side_effect = [bench.ServiceError("down"), bench.ServiceError("offline"),
                                      ({"content": "ok"}, {"finish": "stop", "generated": 1, "stream_s": .1})]
        args = (client, self.root, "knowledge", "01", 1)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(bench.run(*args), "error")
            self.assertEqual(bench.run(*args), "error")
            self.assertEqual(bench.run(*args, retry_errors=True), "error")
            self.assertEqual(bench.run(*args, retry_errors=True), "complete")
            self.assertEqual(bench.run(*args, retry_errors=True), "complete")
        self.assertEqual(client.request.call_count, 3)
        row = json.loads((self.root / "knowledge-01.json").read_text())
        self.assertEqual([x["error"] for x in row["prior_errors"]],
                         ["ServiceError: down", "ServiceError: offline"])


if __name__ == "__main__":
    unittest.main()
