import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "files/gpus.sh"
TOOLS = {  # Stand-ins that write down what they are asked to do.
    "systemctl": 'case $1 in is-active) cat state; [ "$(cat state)" = active ];; stop) echo stop >>log; echo inactive >state;; start) [ ! -e lock ] && echo start >>log && echo active >state;; esac',
    "nvidia-smi": 'cat gpu-users; [ "$(cat state)" != active ] || echo "1, sglang, 80000 MiB"',
    "docker": "echo docker $* >>log",
    "work": 'echo "work while $(cat state)" >>log; exit ${WORK_EXIT:-0}',
}


class GpusTest(unittest.TestCase):
    """The endpoint must come back however a run ends."""

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, code in TOOLS.items():
            (self.folder / name).write_text(f"#!/bin/bash\n{code}\n")
            (self.folder / name).chmod(0o755)
        for name in ("log", "gpu-users"):
            (self.folder / name).write_text("")

    def run_script(self, state="active", **changes):
        """One run as systemd does it: borrow, and give back afterwards in any case."""
        (self.folder / "state").write_text(f"{state}\n")
        environment = {**os.environ, "PATH": f"{self.folder}:{os.environ['PATH']}", "SFT_LOCK": "lock", "SFT_BEFORE": "before", "SFT_PAUSE": "0", **changes}
        call = lambda *arguments: subprocess.run(["bash", str(SCRIPT), *arguments], cwd=self.folder, env=environment).returncode
        code = call("borrow", "output", "work")
        self.assertEqual(call("give-back"), 0)
        return code, (self.folder / "log").read_text().splitlines(), (self.folder / "state").read_text().strip(), (self.folder / "output").read_text()

    def test_the_endpoint_stops_for_the_work_and_returns(self):
        for exit_code in (0, 7):
            code, log, state, _ = self.run_script(WORK_EXIT=str(exit_code))
            self.assertEqual((code, log, state), (exit_code, ["stop", "work while inactive", "docker rm --force sft", "start"], "active"))
            self.assertFalse((self.folder / "lock").exists() or (self.folder / "before").exists())
            (self.folder / "log").write_text("")

    def test_an_endpoint_that_is_still_starting_returns_too(self):
        self.assertEqual(self.run_script("activating")[1], ["stop", "work while inactive", "docker rm --force sft", "start"])

    def test_an_endpoint_that_was_off_stays_off(self):
        self.assertEqual(self.run_script("inactive")[1:3], (["work while inactive", "docker rm --force sft"], "inactive"))

    def test_nothing_runs_while_others_use_the_gpus(self):
        (self.folder / "gpu-users").write_text("4242, python3, 512 MiB\n")
        code, log, state, output = self.run_script()
        self.assertEqual((code, log, state), (1, ["stop", "docker rm --force sft", "start"], "active"))
        self.assertIn("4242, python3", output)

    def test_the_lock_of_another_run_is_respected(self):
        (self.folder / "lock").mkdir()
        code, log, state, output = self.run_script()
        self.assertEqual((code, log, state), (1, [], "active"))
        self.assertTrue((self.folder / "lock").exists())
        self.assertIn("Another training run holds lock", output)


if __name__ == "__main__":
    unittest.main()
