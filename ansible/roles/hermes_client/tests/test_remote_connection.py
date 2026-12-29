"""Exercise registration against the installed pinned Hermes in an isolated temporary home."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROLE = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("HERMES_TEST_SOURCE", Path.home() / ".hermes/hermes-agent"))


@unittest.skipUnless((SOURCE / "hermes_cli/gateway_connections.py").is_file(),
                     "Set HERMES_TEST_SOURCE to the matching Hermes checkout")
class ConnectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.store = self.home / "gateway-connections.json"
        self.before = {
            "version": 2, "revision": 5, "primary": "local", "lastUsed": "existing",
            "launchMode": "last-used", "connections": [
                {"id": "local", "kind": "local", "label": "This device"},
                {"id": "existing", "kind": "remote", "label": "Existing",
                 "url": "http://other.example", "authMode": "token",
                 "token": {"encoding": "plain", "value": "existing-secret"}}],
        }
        self.store.write_text(json.dumps(self.before))

    def run_registration(self, connection_id="blackwells1-persistent", *, activate=False):
        return subprocess.run([
            sys.executable, "-B", str(ROLE / "files/remote_connection.py"), str(SOURCE),
            connection_id, "blackwells1 (persistent)", "http://127.0.0.1:19120",
            "--activate" if activate else "--keep-selection"],
            input="new-test-token", text=True, capture_output=True,
            env={**os.environ, "HERMES_HOME": str(self.home), "PYTHONDONTWRITEBYTECODE": "1"})

    def test_addition_is_idempotent_and_does_not_switch_chats(self):
        first = self.run_registration()
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stdout.strip(), "changed")
        document = json.loads(self.store.read_text())
        for key in ["primary", "lastUsed", "launchMode"]:
            self.assertEqual(document[key], self.before[key])
        self.assertEqual(document["connections"][:2], self.before["connections"])
        added = document["connections"][2]
        self.assertEqual(added["kind"], "remote")
        self.assertEqual(added["token"]["value"], "new-test-token")
        self.assertEqual(self.store.stat().st_mode & 0o777, 0o600)
        second = self.run_registration()
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(second.stdout.strip(), "ok")
        self.assertEqual(json.loads(self.store.read_text()), document)
        self.assertFalse((self.home / "state.db").exists())

    def test_collision_and_corrupt_registry_are_refused_without_changes(self):
        before = self.store.read_bytes()
        self.assertNotEqual(self.run_registration("existing").returncode, 0)
        self.assertEqual(self.store.read_bytes(), before)
        self.store.write_text("corrupt registry")
        self.assertNotEqual(self.run_registration().returncode, 0)
        self.assertEqual(self.store.read_text(), "corrupt registry")

    def test_explicit_activation_selects_the_persistent_remote_at_launch(self):
        result = self.run_registration(activate=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        document = json.loads(self.store.read_text())
        self.assertEqual(document["primary"], "blackwells1-persistent")
        self.assertEqual(document["lastUsed"], "blackwells1-persistent")
        self.assertEqual(document["launchMode"], "primary")


if __name__ == "__main__":
    unittest.main()
