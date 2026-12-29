"""Exercise the real one-shot tasks against a loopback chat endpoint."""
import json
import subprocess
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.received = (self.path, self.headers.get("Authorization"), request)
        message = {"content": self.server.answer, "reasoning": "private reasoning"}
        body = json.dumps({
            "model": request["model"],
            "choices": [{"finish_reason": self.server.finish, "message": message}],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class ReviewTest(unittest.TestCase):
    def test_only_complete_private_answers_are_saved_once(self):
        root = Path(__file__).resolve().parents[3]
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        prompt = folder / "question.txt"
        prompt.write_text("proposal {{ do_not_template }}")
        result = folder / "question.txt.kimi.md"
        play = folder / "review.yml"
        play.write_text("""---
- hosts: localhost
  gather_facts: false
  vars:
    kimi_key:
      content: "{{ 'fake-key' | b64encode }}"
    kimi_prompt: "{{ lookup('file', kimi_input) }}"
  tasks:
    - ansible.builtin.import_role:
        name: kimi
        tasks_from: review
""")
        server = self.enterContext(HTTPServer(("127.0.0.1", 0), Endpoint))
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        cmd = ["./run", str(play), "-i", "localhost,", "-c", "local",
               "-e", f"ansible_remote_tmp={folder}/tmp",
               "-e", f"kimi_api_port={server.server_port}", "-e", f"kimi_input={prompt}"]
        for reason, success in [("length", False), ("stop", True), ("stop", False)]:
            server.finish = reason
            server.answer = "replacement" if result.exists() else "answer {{ 230 + 340 }}"
            server.received = None
            run = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=45, check=False)
            logs = run.stdout + run.stderr
            self.assertEqual(run.returncode == 0, success, logs)
            self.assertIsNotNone(server.received, logs)
            path, auth, request = server.received
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(auth, "Bearer fake-key")
            self.assertEqual(request["model"], "nvidia/Kimi-K3.1-Pro-NVFP4")
            self.assertEqual(request["reasoning_effort"], "max")
            self.assertEqual(request["messages"][1]["content"], prompt.read_text())
            for private in ("fake-key", "do_not_template", "answer {{", "private reasoning"):
                self.assertNotIn(private, logs)
            if reason == "length":
                self.assertFalse(result.exists())
            else:
                self.assertEqual(result.read_text(), "answer {{ 230 + 340 }}\n")
                self.assertEqual(result.stat().st_mode & 0o777, 0o600)
