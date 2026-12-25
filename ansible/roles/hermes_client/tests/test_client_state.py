"""Exercise local install guards and Desktop publication without invoking a GUI."""

import importlib.machinery
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock


HELPER = Path(__file__).resolve().parents[1] / "files/client_state.py"
LOADER = importlib.machinery.SourceFileLoader("hermes_client_state_under_test", str(HELPER))
SPEC = importlib.util.spec_from_loader(LOADER.name, LOADER)
client = importlib.util.module_from_spec(SPEC)
LOADER.exec_module(client)


class ClientStateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source tree"
        self.launcher = self.root / "bin/hermes"
        self.origin = "https://example.invalid/owned/hermes-agent.git"
        self.revision = "a" * 40
        self.built = self.root / "build/Hermes.app"
        self.installed = self.root / "Applications/Hermes.app"
        self.receipt = self.root / "desktop-receipt.json"

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.source), *args], text=True, stderr=subprocess.PIPE
        ).strip()

    def source_checkout(self):
        self.source.mkdir()
        self.git("init", "--quiet")
        (self.source / ".gitignore").write_text(".hermes/\n.hermes-bootstrap-complete\n")
        (self.source / "README.md").write_text("owned source\n")
        self.git("add", ".gitignore", "README.md")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "fixture")
        self.git("remote", "add", "origin", self.origin)
        self.revision = self.git("rev-parse", "HEAD")
        (self.source / ".hermes/bin").mkdir(parents=True)
        (self.source / ".hermes/bin/hermes").write_text("fixture")
        (self.source / ".hermes-bootstrap-complete").write_text(json.dumps({
            "schemaVersion": 1, "pinnedCommit": self.revision,
        }))
        self.launcher.parent.mkdir()
        self.launcher.write_text("#!/bin/sh\nexit 0\n")
        self.launcher.chmod(0o755)

    def bundle(self, destination, payload="same-build", **stamp_overrides):
        (destination / "Contents/Resources").mkdir(parents=True)
        executable = destination / "Contents/MacOS/Hermes"
        executable.parent.mkdir()
        executable.write_text(payload)
        executable.chmod(0o755)
        stamp = {"schemaVersion": 1, "payload": "bootstrap", "distribution": "desktop-app",
                 "updateMechanism": "self", "commit": self.revision, "dirty": False}
        stamp.update(stamp_overrides)
        (destination / "Contents/Resources/install-stamp.json").write_text(json.dumps(stamp))

    def fake_macos(self, running=False, invalid_staged=False):
        def run(argv, **kwargs):
            if argv[0] == "/usr/bin/pgrep":
                return subprocess.CompletedProcess(argv, 0 if running else 1)
            if argv[0] == "/usr/bin/codesign":
                invalid = invalid_staged and ".hermes-desktop-" in str(argv[-1])
                return subprocess.CompletedProcess(argv, 1 if invalid else 0)
            if argv[0] == "/usr/bin/ditto":
                shutil.copytree(argv[1], argv[2])
                return subprocess.CompletedProcess(argv, 0)
            raise AssertionError(f"Unexpected external command: {argv[0]}")
        return mock.patch.object(client.subprocess, "run", side_effect=run)

    def test_missing_install_is_not_ready(self):
        self.assertFalse(client.install_state(self.source, self.launcher, self.revision,
                                              self.origin)["bootstrap_ready"])

    def test_pinned_clean_install_is_adopted_without_writes(self):
        self.source_checkout()
        marker = self.source / ".hermes-bootstrap-complete"
        before = marker.stat().st_mtime_ns
        self.assertTrue(client.install_state(self.source, self.launcher, self.revision,
                                             self.origin)["bootstrap_ready"])
        self.assertEqual(marker.stat().st_mtime_ns, before)
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_different_origin_or_pin_refuses_existing_checkout(self):
        self.source_checkout()
        for revision, origin in [("0" * 40, self.origin), (self.revision, "https://example.invalid/other")]:
            with self.subTest(revision=revision, origin=origin), self.assertRaisesRegex(ValueError, "refusing"):
                client.install_state(self.source, self.launcher, revision, origin)
        self.assertEqual(self.git("rev-parse", "HEAD"), self.revision)

    def test_user_edits_refuse_installer_and_remain_intact(self):
        self.source_checkout()
        readme = self.source / "README.md"
        readme.write_text("uncommitted user work\n")
        with self.assertRaisesRegex(ValueError, "local changes"):
            client.install_state(self.source, self.launcher, self.revision, self.origin)
        self.assertEqual(readme.read_text(), "uncommitted user work\n")

    def test_nonexecutable_launcher_is_not_ready(self):
        self.source_checkout()
        self.launcher.chmod(0o600)
        self.assertFalse(client.install_state(self.source, self.launcher, self.revision,
                                              self.origin)["bootstrap_ready"])

    def test_existing_running_matching_app_is_adopted_without_copy_or_restart(self):
        self.bundle(self.built)
        self.bundle(self.installed)
        executable = self.installed / "Contents/MacOS/Hermes"
        before = executable.stat().st_mtime_ns
        with self.fake_macos(running=True) as run:
            first = client.install_desktop(self.built, self.installed, self.revision, self.receipt)
            receipt_before = self.receipt.stat().st_mtime_ns
            second = client.install_desktop(self.built, self.installed, self.revision, self.receipt)
        self.assertTrue(first["changed"])  # Only the adoption receipt is new.
        self.assertFalse(second["changed"])
        self.assertEqual(executable.stat().st_mtime_ns, before)
        self.assertEqual(self.receipt.stat().st_mtime_ns, receipt_before)
        self.assertEqual(self.receipt.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("/usr/bin/ditto", [call.args[0][0] for call in run.call_args_list])

    def test_verified_app_is_adopted_when_build_cache_is_missing(self):
        self.bundle(self.installed)
        with self.fake_macos(running=True) as run:
            first = client.install_desktop(self.built, self.installed, self.revision, self.receipt)
            second = client.install_desktop(self.built, self.installed, self.revision, self.receipt)
        self.assertTrue(first["installed_ready"])
        self.assertFalse(second["changed"])
        self.assertEqual({call.args[0][0] for call in run.call_args_list}, {"/usr/bin/codesign"})

    def test_running_app_cannot_be_replaced(self):
        self.bundle(self.built)
        self.bundle(self.installed, payload="old build", commit="b" * 40)
        with self.fake_macos(running=True) as run, self.assertRaisesRegex(ValueError, "Close Hermes Desktop"):
            client.install_desktop(self.built, self.installed, self.revision, self.receipt)
        self.assertEqual((self.installed / "Contents/MacOS/Hermes").read_text(), "old build")
        self.assertFalse(self.receipt.exists())
        self.assertNotIn("/usr/bin/ditto", [call.args[0][0] for call in run.call_args_list])

    def test_foreign_app_is_never_replaced(self):
        self.bundle(self.built)
        self.bundle(self.installed, payload="foreign build", updateMechanism="external")
        with self.fake_macos(), self.assertRaisesRegex(ValueError, "not an owned"):
            client.install_desktop(self.built, self.installed, self.revision, self.receipt)
        self.assertEqual((self.installed / "Contents/MacOS/Hermes").read_text(), "foreign build")

    def test_invalid_staged_copy_preserves_previous_app(self):
        self.bundle(self.built)
        self.bundle(self.installed, payload="old build", commit="b" * 40)
        with self.fake_macos(invalid_staged=True), self.assertRaisesRegex(ValueError, "Staged Desktop copy"):
            client.install_desktop(self.built, self.installed, self.revision, self.receipt)
        self.assertEqual((self.installed / "Contents/MacOS/Hermes").read_text(), "old build")
        self.assertEqual(list(self.installed.parent.glob(".hermes-desktop-*")), [])
        self.assertFalse(self.receipt.exists())

    def test_publish_rename_failure_rolls_back_previous_app(self):
        self.bundle(self.built)
        self.bundle(self.installed, payload="old build", commit="b" * 40)
        real_rename = Path.rename

        def fail_publish(path, target):
            if path.name == "Hermes.app" and path.parent.name.startswith(".hermes-desktop-"):
                raise OSError("fixture publication failed")
            return real_rename(path, target)

        with self.fake_macos(), mock.patch.object(Path, "rename", fail_publish):
            with self.assertRaisesRegex(OSError, "publication failed"):
                client.install_desktop(self.built, self.installed, self.revision, self.receipt)
        self.assertEqual((self.installed / "Contents/MacOS/Hermes").read_text(), "old build")
        self.assertFalse(self.receipt.exists())

    def test_failed_rollback_retains_previous_bundle_for_recovery(self):
        self.bundle(self.built)
        self.bundle(self.installed, payload="old build", commit="b" * 40)
        real_rename = Path.rename

        def fail_publish_and_rollback(path, target):
            if path.name == "Hermes.app" and path.parent.name.startswith(".hermes-desktop-"):
                # Simulate another process creating the destination after it moved aside.
                self.installed.mkdir()
                (self.installed / "other-process-file").write_text("keep")
                raise OSError("fixture publication failed")
            if path.name == "previous.app":
                raise OSError("fixture rollback failed")
            return real_rename(path, target)

        with self.fake_macos(), mock.patch.object(Path, "rename", fail_publish_and_rollback):
            with self.assertRaises(OSError):
                client.install_desktop(self.built, self.installed, self.revision, self.receipt)
        backups = list(self.installed.parent.glob(".hermes-desktop-*/previous.app"))
        self.assertEqual(len(backups), 1, "The previous app must survive a failed rollback")
        self.assertEqual((backups[0] / "Contents/MacOS/Hermes").read_text(), "old build")
        self.assertEqual((self.installed / "other-process-file").read_text(), "keep")
        self.assertFalse(self.receipt.exists())

    def test_app_started_during_copy_is_not_replaced(self):
        self.bundle(self.built)
        self.bundle(self.installed, payload="old build", commit="b" * 40)
        with self.fake_macos(), mock.patch.object(client, "desktop_running", side_effect=[False, True]):
            with self.assertRaisesRegex(ValueError, "Close Hermes Desktop"):
                client.install_desktop(self.built, self.installed, self.revision, self.receipt)
        self.assertEqual((self.installed / "Contents/MacOS/Hermes").read_text(), "old build")
        self.assertFalse(self.receipt.exists())

    def test_successful_publication_and_second_apply_are_idempotent(self):
        self.bundle(self.built, payload="new build")
        self.bundle(self.installed, payload="old build", commit="b" * 40)
        with self.fake_macos() as run:
            self.assertTrue(client.install_desktop(self.built, self.installed,
                                                   self.revision, self.receipt)["changed"])
            self.assertFalse(client.install_desktop(self.built, self.installed,
                                                    self.revision, self.receipt)["changed"])
        self.assertEqual((self.installed / "Contents/MacOS/Hermes").read_text(), "new build")
        self.assertEqual(sum(call.args[0][0] == "/usr/bin/ditto" for call in run.call_args_list), 1)
        self.assertEqual(list(self.installed.parent.glob(".hermes-desktop-*")), [])

    def test_symlink_bundle_or_receipt_is_refused(self):
        self.bundle(self.built)
        self.installed.parent.mkdir()
        self.installed.symlink_to(self.built, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlinks"):
            client.desktop_state(self.built, self.installed, self.revision)
        target = self.root / "unrelated.json"
        target.write_text("user data")
        self.receipt.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "symlink"):
            client.write_receipt(self.receipt, {"new": "receipt"})
        self.assertEqual(target.read_text(), "user data")


if __name__ == "__main__":
    unittest.main()
