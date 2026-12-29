"""Exercise both ends of compare.py using fake SSH and loopback HTTP responses."""

import io
import json
import shlex
import subprocess
import threading
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import compare

BASE = compare.HOSTS["flash"][1]
ADAPTER = "xiaobots/flash-sft-trial_1"
KEY = "dummy-test-credential-for-loopback"


class ComparisonTest(unittest.TestCase):
    def test_same_prompt_and_parameters_travel_on_stdin_concurrently(self):
        prompt = "Inspect 'this' $(not-a-command)\nand this too"
        for args in (["compare.py", prompt], ["compare.py"]):
            sent = {}
            both = threading.Barrier(2)

            def ssh(cmd, *, input, **kwargs):
                self.assertIn("StrictHostKeyChecking=yes", cmd)
                self.assertIn("ForwardAgent=no", cmd)
                self.assertNotIn(prompt, " ".join(cmd))
                self.assertEqual(shlex.split(cmd[-1]), ["sudo", "-n", "python3", "-IB", "-c", compare.REMOTE])
                host = cmd[-2]
                sent[host] = json.loads(input)
                both.wait(timeout=2)
                model = BASE if host == "blackwells0" else ADAPTER
                row = dict(model=model, answer="Answer from " + host, seconds=0.51)
                return subprocess.CompletedProcess(cmd, 0, json.dumps(row), "")

            out = io.StringIO()
            with patch("sys.argv", args), patch("sys.stdin", io.StringIO(prompt)), \
                    patch("compare.subprocess.run", side_effect=ssh), redirect_stdout(out):
                compare.main()
            self.assertFalse(sent["blackwells0"].pop("candidate"))
            self.assertTrue(sent["blackwells1"].pop("candidate"))
            self.assertEqual(sent["blackwells0"], sent["blackwells1"])
            req = sent["blackwells0"]["request"]
            self.assertEqual(req["messages"], [{"role": "user", "content": prompt}])
            self.assertEqual((req["temperature"], req["reasoning_effort"]), (0, "low"))
            self.assertIn(ADAPTER, out.getvalue())
            self.assertIn("0.51 s", out.getvalue())
            self.assertLess(out.getvalue().index("Answer from blackwells0"),
                            out.getvalue().index("Answer from blackwells1"))

    def remote(self, candidate, ids, model, answer="Final answer"):
        catalog = {"data": [{"id": name} for name in ids]}
        message = {"content": answer, "reasoning": "hidden", "reasoning_content": "hidden"}
        completion = {"model": model, "choices": [{"finish_reason": "stop", "message": message}]}
        job = dict(base=BASE, candidate=candidate, timeout=10, request={"temperature": 0})
        out = io.StringIO()
        with patch("http.client.HTTPConnection") as http, patch("pathlib.Path.read_text", return_value=KEY), \
                patch("sys.stdin", io.StringIO(json.dumps(job))), redirect_stdout(out):
            conn = http.return_value
            response = conn.getresponse.return_value
            response.status = 200
            response.read.side_effect = [json.dumps(catalog), json.dumps(completion)]
            try:
                exec(compare.REMOTE, {})  # Fixed program only. Both I/O boundaries are mocked.
            except SystemExit as exc:
                self.assertEqual(exc.code, 1)
        self.assertNotIn(KEY, out.getvalue())
        self.assertNotIn("hidden", out.getvalue())
        return json.loads(out.getvalue()), conn.request.call_args_list

    def test_remote_selects_expected_id_and_returns_only_final_answer(self):
        for candidate, ids, model in ((False, [BASE], BASE), (True, [ADAPTER, BASE], ADAPTER)):
            row, calls = self.remote(candidate, ids, model)
            self.assertEqual((row["model"], row["answer"]), (model, "Final answer"))
            self.assertEqual(json.loads(calls[1].args[2])["model"], model)
            self.assertEqual(calls[0].args[3], calls[1].args[3])
            self.assertEqual(calls[1].args[3]["Authorization"], "Bearer " + KEY)

    def test_remote_rejects_wrong_catalog_response_id_and_unsafe_output(self):
        for candidate, ids in ((False, [BASE, ADAPTER]), (True, [BASE]), (True, [ADAPTER]),
                               (True, [BASE, ADAPTER, ADAPTER + "-extra"]), (True, [BASE, "another"])):
            row, calls = self.remote(candidate, ids, BASE)
            self.assertIn("catalog", row["error"])
            self.assertEqual(len(calls), 1)
        row, _ = self.remote(True, [BASE, ADAPTER], BASE)
        self.assertIn("mismatch", row["error"])
        for answer in (KEY, None, "[THINK]hidden[/THINK]"):
            row, _ = self.remote(False, [BASE], BASE, answer)
            self.assertIn("error", row)
