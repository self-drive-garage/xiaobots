"""Exercise the Mac service and model receipt without launching jobs or downloading weights."""
import hashlib
import importlib.util
from pathlib import Path
import plistlib
import socket
import tempfile
import unittest
from unittest.mock import patch


def load(name):
    path = Path(__file__).resolve().parents[1] / "files" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


service = load("service")
weights = load("weights")


class ServiceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.options = service.config(self.root / "ds4", self.root / "model.gguf", 18085, 65536, 640)
        self.plist = self.root / (service.LABEL + ".plist")
        run = patch.object(service.subprocess, "run")
        self.run = run.start()
        self.addCleanup(run.stop)

    def test_bootstrap_once_and_leave_running_job_alone(self):
        with patch.object(service, "status", return_value=None):
            self.assertTrue(service.ensure(self.root, self.options, 0))
        self.assertEqual([call.args[0][1] for call in self.run.call_args_list], ["bootstrap", "kickstart"])
        config = plistlib.loads(self.plist.read_bytes())
        self.assertFalse(config["RunAtLoad"])
        args = config["ProgramArguments"]
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertIn("--ssd-streaming", args)
        self.assertIn("--metal", args)
        self.assertNotIn("--prefill-chunk", args)
        self.assertEqual(args[args.index("--ctx") + 1], "65536")
        self.assertNotIn("--cors", args)
        self.run.reset_mock()
        with patch.object(service, "status", return_value=f"\tpath = {self.plist}\n\tpid = 123\n"):
            self.assertFalse(service.ensure(self.root, self.options, 18085))
        self.run.assert_not_called()

    def test_conflicts_never_replace_or_stop_another_job(self):
        with patch.object(service, "status", return_value=None):
            with socket.socket() as occupied:
                occupied.bind(("127.0.0.1", 0))
                occupied.listen()
                with self.assertRaises(OSError):
                    service.ensure(self.root, self.options, occupied.getsockname()[1])
            self.assertFalse(self.plist.exists())
            before = plistlib.dumps({"Label": "foreign"})
            self.plist.write_bytes(before)
            with self.assertRaises(ValueError):
                service.ensure(self.root, self.options, 18085)
            self.assertEqual(self.plist.read_bytes(), before)
        self.run.assert_not_called()

    def test_refuse_redirected_log(self):
        (self.root / "server.log").symlink_to(self.root / "other")
        with self.assertRaises(ValueError):
            service.ensure(self.root, self.options, 0)
        self.run.assert_not_called()

    @patch.object(service.time, "sleep")
    def test_listener_must_belong_to_the_selected_job(self, sleep):
        with patch.object(service, "status", return_value="pid = 100\n"):
            self.run.return_value.stdout = "p100\nn127.0.0.1:18085\n"
            service.wait_for_listener(18085)
            args = self.run.call_args.args[0]
            self.assertIn("-a", args)
            self.assertEqual(args[args.index("-p") + 1], "100")
        with patch.object(service, "status", return_value="last exit code = 2\n"):
            with self.assertRaises(RuntimeError):
                service.wait_for_listener(18085)


class WeightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        item = {"path": "sample.gguf", "size": 4, "algorithm": "sha256",
                "digest": hashlib.sha256(b"GGUF").hexdigest()}
        fixture = patch.object(weights, "WEIGHT", item)
        fixture.start()
        self.addCleanup(fixture.stop)
        self.model = self.root / item["path"]

    def test_publish_complete_partial_and_recheck_changed_file(self):
        part = self.root / ".partial" / self.model.name
        part.parent.mkdir()
        part.write_bytes(b"GGUF")
        with patch.object(weights.shutil, "disk_usage") as disk:
            disk.return_value.free = 11 * 1024**3
            self.assertTrue(weights.stage(self.root)["changed"])
        self.assertEqual(self.model.read_bytes(), b"GGUF")
        self.assertEqual(self.model.stat().st_mode & 0o777, 0o600)
        self.assertFalse(weights.stage(self.root)["changed"])
        self.model.write_bytes(b"oops")
        with self.assertRaises(ValueError):
            weights.stage(self.root)
        self.assertEqual(self.model.read_bytes(), b"oops")

    def test_reject_redirect_and_check_free_space_before_download(self):
        with patch.object(weights.shutil, "disk_usage") as disk:
            disk.return_value.free = 5
            with self.assertRaises(ValueError):
                weights.stage(self.root)
        self.model.symlink_to(self.root / "other")
        with self.assertRaises(ValueError):
            weights.stage(self.root)
