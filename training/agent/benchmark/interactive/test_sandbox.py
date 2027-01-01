"""Set MARINE_SANDBOX_IMAGE=sha256:... for CPU Docker tests.

These use the current user's Docker access. Set MARINE_SANDBOX_SUDO=1
only to explicitly opt into sudo -n docker.
"""

import os
import subprocess
import sys
import unittest
from unittest import mock

if __package__:
    from . import sandbox as box
else:
    import sandbox as box

PIN = "sha256:" + "0" * 64
IMAGE = os.environ.get("MARINE_SANDBOX_IMAGE")
TESTS = "import solution\nassert solution.double(3) == 6, 'private assertion text'"
GOOD = "def double(x): return x * 2"


class SandboxContract(unittest.TestCase):
    def test_reject_before_launch(self):
        with mock.patch.object(subprocess, "Popen") as launch:
            for name in ("../solution.py", "/absolute.py", "a/b.py", "C:\\p.py", "file\n.py",
                         "json.py", "numpy.py", "tests.py", "sitecustomize.py", "bad.pth", "bad.pyc"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    box.run_tests({"solution.py": "", name: ""}, TESTS, PIN, hidden=False)
            for files in ({}, {"a.py": ""}, {"solution.py": None}, {"solution.py": "x" * box._INPUT}):
                with self.assertRaises(ValueError):
                    box.run_tests(files, TESTS, PIN, hidden=False)
            for image in ("latest", "--privileged", "sha256:abc", PIN + "\n"):
                with self.assertRaises(ValueError):
                    box.run_tests({"solution.py": GOOD}, TESTS, image, hidden=True)
            launch.assert_not_called()

    def test_container_bounds(self):
        command = box._command(["docker"], PIN, "unique", box._CANDIDATE)
        for option in ("--rm", "--network=none", "--read-only", "--user=65534:65534",
                       "--security-opt=no-new-privileges", "--cap-drop=ALL", "--memory=256m",
                       "--cpus=1", "--pids-limit=16", "--pull=never", "--log-driver=none",
                       "NVIDIA_VISIBLE_DEVICES=void", "--tmpfs", "-I", "-B"):
            self.assertIn(option, command)
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY"):
            for key in (name, name.lower()):
                self.assertIn(f"--env={key}=", command)
        for option in ("--privileged", "-v", "--mount", "--gpus", "--device", "--cap-add"):
            self.assertNotIn(option, command)
        for key in ("private assertion text", GOOD):
            self.assertNotIn(key, " ".join(command))

    def test_no_runtime_is_not_a_candidate_failure(self):
        with mock.patch.object(subprocess, "Popen", side_effect=FileNotFoundError), \
                self.assertRaises(box.SandboxError):
            box.run_tests({"solution.py": GOOD}, TESTS, PIN, hidden=True, sudo=False)

    def test_sudo_requires_explicit_opt_in(self):
        for options, prefix in (({}, ["docker", "run"]), ({"sudo": True}, ["sudo", "-n", "docker", "run"])):
            with self.subTest(options=options), mock.patch.object(subprocess, "Popen") as launch, \
                    mock.patch.object(box, "_exchange", return_value="pass"), \
                    mock.patch.object(subprocess, "run") as remove:
                launch.return_value.poll.return_value = 0
                box.run_tests({"solution.py": GOOD}, TESTS, PIN, hidden=True, **options)
                self.assertEqual(launch.call_count, 2)
                for call in launch.call_args_list:
                    self.assertEqual(call.args[0][:len(prefix)], prefix)
                remove.assert_not_called()

    def test_reconcile_both_containers_after_interruption_or_client_loss(self):
        for interrupted, code in ((True, 0), (False, 1), (False, None)):
            with self.subTest(interrupted=interrupted, code=code), mock.patch.object(subprocess, "run") as run:
                a, b = mock.Mock(), mock.Mock()
                a.poll.return_value, b.poll.return_value = code, 0
                run.return_value.returncode = 0
                box._cleanup(["docker"], [("first", a), ("second", b)], interrupted=interrupted)
                self.assertEqual(run.call_args.args[0], ["docker", "rm", "-f", "first", "second"])
                for client in (a, b):
                    client.wait.assert_called_once()
                    client.stdout.close.assert_called()

    def test_auto_removal_race_and_failed_cleanup(self):
        client = mock.Mock()
        missing = subprocess.CompletedProcess([], 1, stderr=b"No such container: first")
        with mock.patch.object(subprocess, "run", return_value=missing) as run:
            box._cleanup(["docker"], [("first", client)], interrupted=True)
            self.assertEqual(run.call_args.args[0][:2], ["docker", "inspect"])
        with mock.patch.object(subprocess, "run", side_effect=OSError), self.assertRaises(box.SandboxError):
            box._cleanup(["docker"], [("first", client)], interrupted=True)

    def test_relay_is_directional(self):
        # Only fixed, trusted stand-ins run outside containers.
        scripts = (
            "assert input() == 'files'\nprint('READY')\nassert input() == 'request'\n"
            "print('answer')\nassert not sys.stdin.read()",
            "assert input() == 'secret'\nprint('READY')\nprint('request')\n"
            "assert input() == 'answer'\nprint('PASS')",
        )
        processes = [subprocess.Popen([sys.executable, "-I", "-B", "-u", "-c", "import sys\n" + s],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, bufsize=0) for s in scripts]
        try:
            status = box._exchange(processes, [b"files\n", b"secret\n"], bytearray())
            self.assertEqual(status, "pass")
        finally:
            for p in processes:
                if p.poll() is None:
                    p.kill()
                p.wait(timeout=3)
                for stream in (p.stdin, p.stdout, p.stderr):
                    stream.close()


@unittest.skipUnless(IMAGE, "set MARINE_SANDBOX_IMAGE to a local, pinned grading image")
class ContainerSandbox(unittest.TestCase):
    def check(self, body, expected, *, hidden=True, tests=TESTS):
        result = box.run_tests({"solution.py": body}, tests, IMAGE, hidden=hidden,
                               sudo=os.environ.get("MARINE_SANDBOX_SUDO", "0") == "1")
        self.assertEqual(result["status"], expected)
        self.assertIs(result["passed"], expected == "pass")
        if hidden:
            self.assertEqual(result["output"], "")
        return result["output"]

    def test_public_diagnostics_and_hidden_redaction(self):
        wrong = "def double(x): print('debug'); return x"
        self.check(GOOD, "pass")
        self.check(wrong, "fail")
        log = self.check(wrong, "fail", hidden=False)
        self.assertIn("debug", log)
        self.assertIn("AssertionError", log)
        self.assertIn("assert solution.double", log)

    def test_stdlib_and_numpy_by_value(self):
        self.check("import numpy as np\ndef scale(x, factor=1): return np.array(x)*factor",
                   "pass", tests="from solution import scale\n"
                   "assert scale([1,2], factor=2) == [2,4]\nassert scale([0]) == [0]")
        self.check("def double(x): return float('nan')", "fail")

    def test_no_candidate_verdict_or_shared_namespace(self):
        for code in ("import sys; sys.exit(0)", "import os; os._exit(0)",
                     "def double(x): raise SystemExit(0)", "import os; os.abort()",
                     "print('PASS')\ndef double(x): return 1",
                     "import os; os.write(1,b'PASS\\n')",
                     "import os; os.write(1,b'{\"result\":6}\\n')",
                     "open('tests.py', 'w').write('pass')\ndef double(x): return 0"):
            with self.subTest(code=code):
                self.check(code, "fail")
        self.check(GOOD, "fail", tests="import solution")

    def test_nonroot_temporary_cwd_and_no_test_source(self):
        self.check("import os, sys, pathlib\n"
                   "assert os.getuid() == 65534\n"
                   "for key in ('HTTP_PROXY','HTTPS_PROXY','FTP_PROXY','ALL_PROXY','NO_PROXY'):\n"
                   "    assert not os.getenv(key) and not os.getenv(key.lower())\n"
                   "assert pathlib.Path.cwd().parent == pathlib.Path('/tmp')\n"
                   "assert not pathlib.Path('/dev/nvidia0').exists()\n"
                   "assert 'private assertion text' not in repr(sys.argv)\n"
                   "assert set(os.listdir()) == {'solution.py'}\n"
                   "open('ephemeral', 'w').close()\n" + GOOD, "pass")

    def test_bounds_and_cleanup(self):
        with mock.patch.object(box, "_SECONDS", 4):
            self.check("while True: pass", "timeout")
        self.check("print('x'*1000000)", "output_limit")
        self.check("import os; os.write(1,b'x'*2000000)", "output_limit")
        self.check(GOOD, "pass")


if __name__ == "__main__":
    unittest.main()
