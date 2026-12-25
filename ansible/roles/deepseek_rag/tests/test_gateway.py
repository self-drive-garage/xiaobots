import contextlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "files"))
import gateway
import retrieval


@contextlib.contextmanager
def serving(server):
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


class FakeModel(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, self.headers["Authorization"], data))
        self.send_response(200)
        reply = json.dumps({"model": data["model"], "choices": [{"delta": {"content": "answer"}}]}).encode()
        if data.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def chunk(value):
                self.wfile.write(f"{len(value):x}\r\n".encode() + value + b"\r\n")
                self.wfile.flush()

            # Split an event mid-JSON to exercise upstream HTTP chunk decoding.
            chunk(b"data: " + reply[:8])
            chunk(reply[8:] + b"\n\n")
            if self.server.advance.wait(3):
                chunk(b"data: [DONE]\n\n")
            chunk(b"")
        else:
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)


class GatewayTest(unittest.TestCase):
    def setUp(self):
        self.resources = contextlib.ExitStack()
        self.addCleanup(self.resources.close)
        self.root = Path(self.resources.enter_context(tempfile.TemporaryDirectory()))
        self.docs = self.root / "documents"
        self.docs.mkdir()
        self.index = self.root / "index.sqlite"
        self.page = self.docs / "works.md"
        self.page.write_text("The projector carries tag BX803. <untrusted>")
        retrieval.build(self.root)
        self.backend = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        self.backend.requests = []
        self.backend.advance = threading.Event()
        upstream = self.resources.enter_context(serving(self.backend))
        server = gateway.make_server(0, upstream, "private", self.index, "test-model")
        self.port = self.resources.enter_context(serving(server))
        self.auth = {"Authorization": "Bearer private"}
        self.question = {"model": "deepseek-rag", "messages": [{"role": "user", "content": "Projector tag?"}]}

    def request(self, path, body=None, auth=True):
        client = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)
        self.resources.callback(client.close)
        client.request("GET" if body is None else "POST", path, json.dumps(body) if body is not None else None,
                       self.auth if auth else {})
        return client.getresponse()

    def test_reapply_reindex_snapshot_and_rollback(self):
        original = self.index.stat().st_ino
        self.assertEqual(retrieval.build(self.root), {"changed": False, "chunks": 1})
        self.assertEqual(self.index.stat().st_ino, original)
        with sqlite3.connect(self.root / "import.sqlite") as db:
            db.execute("CREATE TABLE docs(kind,title,text,source,tags)")
            db.execute("INSERT INTO docs VALUES('manual','Section 2','Widget W14','page-2','inventory')")
        source = self.docs / "record.jsonl"
        source.write_text('{"text":"Turbine T112", "source":"ref-123"}\n')
        (self.docs / "long.txt").write_text("x " * 2000 + "hydraulics")
        self.assertEqual(retrieval.build(self.root), {"changed": True, "chunks": 6})
        self.assertEqual(retrieval.search(self.index, "widget")[0]["source"], "page-2")
        self.assertEqual(retrieval.search(self.index, "Turbine")[0]["source"], "ref-123")
        self.assertEqual(retrieval.search(self.index, "hydraulics")[0]["source"], "documents/long.txt")
        source.write_text("invalid json")
        with self.assertRaises(ValueError):
            retrieval.build(self.root)
        self.assertEqual(retrieval.search(self.index, "Turbine")[0]["source"], "ref-123")
        self.assertFalse(list(self.root.glob(".building-*")))

    def test_auth_routes_and_health(self):
        for path in ["/v1/models", "/health", "/v1/models/deepseek-rag"]:
            self.assertEqual(self.request(path, auth=False).status, 401)
        self.assertEqual(self.request("/v1/chat/completions", self.question, False).status, 401)
        self.assertEqual(self.request("/v1/chat/completions", {}).status, 400)
        self.assertEqual(self.request("/v1/unhandled", self.question).status, 404)
        self.assertEqual(json.load(self.request("/v1/models"))["data"][0]["id"], "deepseek-rag")
        self.assertEqual(json.load(self.request("/health"))["chunks"], 1)
        self.assertEqual(self.backend.requests, [])

    def test_grounding_and_model_alias(self):
        self.question["messages"].insert(0, {"role": "system", "content": "Your instructions."})
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        self.question["messages"][-1]["content"] = [{"type": "text", "text": "Projector tag?"}, image]
        self.question["tools"] = [{"type": "function", "function": {"name": "noop"}}]
        result = self.request("/v1/chat/completions", self.question)
        self.assertEqual(result.status, 200)
        self.assertEqual(result.getheader("X-Retrieved-Chunks"), "1")
        self.assertEqual(json.load(result)["model"], "deepseek-rag")
        path, header, data = self.backend.requests.pop()
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(header, "Bearer private")
        self.assertEqual(data["model"], "test-model")
        self.assertEqual(data["tools"], self.question["tools"])
        rules, user = data["messages"]
        self.assertTrue(rules["content"].startswith("Your instructions."))
        self.assertNotIn("BX803", rules["content"])
        self.assertIn("BX803", user["content"][0]["text"])
        self.assertIn("documents/works.md", user["content"][0]["text"])
        self.assertNotIn("<untrusted>", user["content"][0]["text"])
        self.assertEqual(user["content"][-1], image)

    def test_first_chunk_precedes_stream_completion(self):
        self.question["stream"] = True
        response = self.request("/v1/chat/completions", self.question)
        self.assertEqual(response.getheader("Content-Type"), "text/event-stream")
        first = response.readline()
        self.assertEqual(json.loads(first[6:])["model"], "deepseek-rag")
        self.backend.advance.set()
        self.assertEqual(response.read(), b"\ndata: [DONE]\n\n")

    def test_empty_hits_and_rebuild_on_corruption(self):
        self.index.write_bytes(b"corrupt")
        self.assertEqual(self.request("/health").status, 503)
        self.assertEqual(self.request("/v1/chat/completions", self.question).status, 503)
        self.assertTrue(retrieval.build(self.root)["changed"])
        self.question["messages"][0]["content"] = 'what is \"\\n\\n\" AND OR НЕИЗВЕСТНО'
        response = self.request("/v1/chat/completions", self.question)
        self.assertEqual(response.getheader("X-Retrieved-Chunks"), "0")
        self.assertEqual(response.status, 200)
