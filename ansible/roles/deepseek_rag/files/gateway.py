"""Loopback OpenAI chat endpoint with local retrieval and streaming."""
import argparse
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit

from retrieval import augment, readonly

ALIAS = "deepseek-rag"
MODEL = {"id": ALIAS, "object": "model", "owned_by": "local", "created": 0}
MAX_BODY = 16 * 1024 * 1024


def alias(data):
    if "model" in data:
        data["model"] = ALIAS
    return json.dumps(data, separators=(",", ":")).encode()


class Chat(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # No prompts, credentials or query strings in the journal.

    def setup(self):
        super().setup()
        self.connection.settimeout(90)

    def response(self, status, data):
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def error(self, status, message):
        self.response(status, {"error": {"message": message, "type": "retrieval_error"}})

    def authorized(self):
        actual = self.headers.get("Authorization", "").encode("latin-1")
        if hmac.compare_digest(actual, self.server.authorization.encode()):
            return True
        self.error(401, "Invalid API key")
        return False

    def do_GET(self):
        if not self.authorized():
            return
        path = urlsplit(self.path).path
        if path == "/v1/models":
            self.response(200, {"object": "list", "data": [MODEL]})
        elif path == "/v1/models/" + ALIAS:
            self.response(200, MODEL)
        elif path == "/health":
            try:
                with readonly(self.server.index) as db:
                    count = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
                self.response(200 if count else 503, {"model": ALIAS, "chunks": count})
            except sqlite3.Error:
                self.error(503, "Index unavailable")
        else:
            self.error(404, "Unknown route")

    def do_POST(self):
        if not self.authorized():
            return
        if urlsplit(self.path).path != "/v1/chat/completions":
            return self.error(404, "Unknown route")
        if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
            return self.error(411, "Content-Length required")
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= MAX_BODY:
                return self.error(413, "Request exceeds body limit")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict) or data.get("model") != ALIAS:
                return self.error(400, "Use the deepseek-rag model")
            data["messages"], hits = augment(self.server.index, data.get("messages"))
        except (ValueError, TypeError, RecursionError):
            return self.error(400, "Invalid chat payload")
        except sqlite3.Error:
            return self.error(503, "Index unavailable")

        data["model"] = self.server.model
        upstream = http.client.HTTPConnection("127.0.0.1", self.server.backend, timeout=900)
        started = False
        try:
            upstream.request("POST", "/v1/chat/completions", json.dumps(data).encode(),
                             {"Content-Type": "application/json", "Authorization": self.server.authorization})
            result = upstream.getresponse()
            if result.status != 200:
                return self.error(result.status if 400 <= result.status < 600 else 502,
                                  "DeepSeek rejected the request or is unavailable")
            stream = result.getheader("Content-Type", "").startswith("text/event-stream")
            payload = None if stream else alias(json.loads(result.read()))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
            self.send_header("X-Retrieved-Chunks", str(hits))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            if payload is not None:
                self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            started = True
            if payload is not None:
                self.wfile.write(payload)
                return
            # Forward complete SSE events as they arrive, including tool calls and [DONE].
            for line in result:
                if line.startswith(b"data:") and line[5:].strip() not in (b"", b"[DONE]"):
                    line = b"data: " + alias(json.loads(line[5:])) + b"\n"
                self.wfile.write(line)
                self.wfile.flush()
        except (OSError, ValueError, http.client.HTTPException):
            if not started:
                self.error(502, "DeepSeek unavailable")
        finally:
            upstream.close()


def make_server(port, backend, key, index, model):
    if not key.strip() or not key.isascii() or not key.isprintable():
        raise ValueError("Missing or invalid API key")
    server = ThreadingHTTPServer(("127.0.0.1", port), Chat)
    server.backend = backend
    server.authorization = "Bearer " + key
    server.index = index
    server.model = model
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--backend", type=int, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    key = Path("/etc/deepseek/api-key").read_text().strip()
    with make_server(args.port, args.backend, key, args.index, args.model) as httpd:
        httpd.serve_forever()
