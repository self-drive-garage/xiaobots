"""Check state preservation, workspace seeding, and auth failures without touching live Hermes."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import unittest
from unittest.mock import patch

from jinja2 import Environment, StrictUndefined
from ruamel.yaml import YAML


ROLE = Path(__file__).resolve().parents[1]
ANSIBLE = ROLE.parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROLE / "files" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


configure = load("configure")
verify = load("verify")
sync_workspace = load("sync_workspace")
workspace_layout = load("workspace_layout")


def render(name):
    env = Environment(undefined=StrictUndefined)
    env.filters["to_json"] = json.dumps
    return env.from_string((ROLE / "templates" / name).read_text()).render(
        mistral_model_id="mistralai/NemoChonk-Flash-422B-A24B-Preview", mistral_api_port=8000,
        mistral_affinity_header="X-Hermes-Affinity",
        mistral_context_length=YAML().load(ANSIBLE / "group_vars/all.yml")["mistral_context_length"],
        hermes_remote_port=9120,
        hermes_remote_workspace="/srv/hermes/workspace/xiaobots",
        hermes_remote_repo="/srv/hermes/workspace/xiaobots/repo", ansible_host="gpu.example",
        hermes_remote_root="/srv/hermes", hermes_remote_home="/srv/hermes/state",
        ansible_user="tester", ansible_facts={"user_gid": 1000, "env": {"HOME": "/home/tester"}})


class StateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_glm_reroute_checks_for_active_work(self):
        token = self.root / "session-token"
        token.write_text("test")
        with patch.object(verify, "get") as get:
            get.return_value = (200, b'{"count": 0}')
            verify.idle("http://localhost", token)
            for response in ((403, b""), (200, b'{"count": 1}')):
                get.return_value = response
                with self.assertRaises(ValueError):
                    verify.idle("http://localhost", token)

    def test_glm_switch_preserves_profiles_work_and_custom_timeouts(self):
        env = Environment(undefined=StrictUndefined)
        env.filters["to_json"] = json.dumps
        variables = YAML().load(ANSIBLE / "roles/glm54/defaults/main.yml")
        template = env.from_string((ROLE / "templates/glm54.yaml.j2").read_text())
        patch = template.render(**variables)
        previous = "GLM-5.4-ModelOpt-NVFP4"
        old_patch = template.render(variables, glm54_model_id=previous, glm54_context_length=1048576)
        target = variables["glm54_model_id"]
        endpoint = f"http://127.0.0.1:{variables['glm54_api_port']}/v1"
        for home in (self.root, self.root / "profiles/marine-robotics"):
            home.mkdir(parents=True, exist_ok=True)
            path = home / "config.yaml"
            path.write_text(
                "model: {default: kimi-model, provider: 'custom:kimi', api_key: stale}\n"
                "providers:\n"
                f"  kimi: {{base_url: '{endpoint}'}}\n"
                "  other: {base_url: 'https://other.example/v1'}\n"
                "  custom:\n"
                "    models:\n"
                "      kimi-model: {stale_timeout_seconds: 14400, timeout_seconds: 15300}\n"
                "agent: {max_turns: 42, reasoning_overrides: {other: high}}\n"
                "auxiliary: {compression: {timeout: 500, api_key: old, api_key_env: OLD}, free_only: true}\n"
                "compression: {threshold: 0.8}\n"
                "delegation: {max_concurrent_children: 3}\n"
                "terminal: {cwd: /project}\n"
            )
            database = home / "state.db"
            database.write_bytes(b"preserve active session")
            self.assertTrue(configure.configure(home, old_patch, route_only=True))
            self.assertTrue(configure.configure(home, patch, route_only=True))
            doc = YAML().load(path)
            model = doc["model"]
            self.assertEqual(model["default"], target)
            self.assertEqual(model["context_length"], variables["glm54_context_length"])
            self.assertEqual(model["base_url"], endpoint)
            self.assertEqual(model["provider"], "custom:glm54")
            self.assertEqual(model["key_env"], "XIAOBOTS_GLM54_API_KEY")
            self.assertNotIn("api_key", model)
            self.assertNotIn("kimi", doc["providers"])
            self.assertIn("other", doc["providers"])
            catalog = doc["providers"]["glm54"]
            self.assertEqual(catalog["default_model"], target)
            self.assertEqual(list(catalog["models"]), [target])
            caps = catalog["models"][target]
            self.assertEqual(caps["context_length"], model["context_length"])
            self.assertTrue(caps["supports_tools"] and caps["supports_reasoning"])
            self.assertFalse(caps["supports_vision"])
            overrides = doc["providers"]["custom"]["models"]
            self.assertEqual(overrides[target], overrides["kimi-model"])
            self.assertEqual(doc["agent"]["reasoning_overrides"], {"other": "high", previous: "low", target: "low"})
            self.assertEqual(doc["agent"]["max_turns"], 42)
            self.assertTrue(doc["auxiliary"]["free_only"])
            auxiliary = doc["auxiliary"]["compression"]
            self.assertEqual(auxiliary["model"], target)
            self.assertEqual(auxiliary["key_env"], model["key_env"])
            self.assertEqual(auxiliary["timeout"], 500)
            self.assertNotIn("api_key", auxiliary)
            self.assertNotIn("api_key_env", auxiliary)
            self.assertEqual(doc["compression"]["threshold"], 0.8)
            self.assertEqual(doc["delegation"]["max_concurrent_children"], 3)
            self.assertEqual(doc["terminal"]["cwd"], "/project")
            self.assertFalse(configure.configure(home, patch, route_only=True))
            self.assertEqual(database.read_bytes(), b"preserve active session")

    def test_configuration_preserves_existing_state_and_is_idempotent(self):
        path = self.root / "config.yaml"
        path.write_text("# keep this\nproviders:\n  other: {base_url: 'https://other.example/v1'}\ncustom: keep\n"
                        "model: {api_key: stale}\nagent: {max_turns: 8, reasoning_overrides: {old: high}}\n"
                        "custom_providers: [{name: legacy}]\nfallback_model: [{model: stale}]\n"
                        "compression: {enabled: false, prepare_ahead: true, threshold: 0.50}\n"
                        "approvals: {mode: manual, timeout: 120}\n"
                        "auxiliary: {compression: {enabled: false, provider: old, api_key: stale}}\n")
        database = self.root / "state.db"
        database.write_bytes(b"existing session data")
        patch = render("config.yaml.j2")
        self.assertTrue(configure.configure(self.root, patch))
        doc = YAML().load(path)
        self.assertEqual(list(doc["providers"]), ["mistral-flash"])
        self.assertEqual(doc["model"]["context_length"], 1_048_576)
        models = doc["providers"]["mistral-flash"]["models"]
        self.assertEqual(models[doc["model"]["default"]]["context_length"], 1_048_576)
        self.assertEqual(doc["providers"]["mistral-flash"]["session_affinity_header"], "X-Hermes-Affinity")
        self.assertEqual(doc["agent"]["reasoning_overrides"], {doc["model"]["default"]: "low"})
        self.assertEqual(doc["agent"]["max_turns"], 8)
        self.assertNotIn("custom_providers", doc)
        self.assertNotIn("fallback_model", doc)
        self.assertNotIn("api_key", doc["model"])
        self.assertNotIn("api_key", doc["auxiliary"]["compression"])
        self.assertFalse(doc["auxiliary"]["compression"]["enabled"])
        self.assertEqual(doc["auxiliary"]["compression"]["model"], doc["model"]["default"])
        self.assertEqual(doc["custom"], "keep")
        self.assertEqual(doc["sessions"]["orphan_end_grace_s"], 0)
        self.assertEqual(doc["compression"], {"enabled": True, "prepare_ahead": False, "threshold": 0.8})
        self.assertEqual(doc["approvals"], {"mode": "off", "timeout": 120})
        self.assertEqual(doc["webapp"]["host"], "127.0.0.1")
        self.assertEqual(doc["model"]["base_url"], "http://127.0.0.1:8000/v1")
        self.assertEqual(doc["terminal"]["cwd"], "/srv/hermes/workspace/xiaobots")
        self.assertIn("# keep this", path.read_text())
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        before = path.stat().st_mtime_ns
        self.assertFalse(configure.configure(self.root, patch))
        self.assertEqual(path.stat().st_mtime_ns, before)
        self.assertEqual(database.read_bytes(), b"existing session data")

    def test_redirected_configuration_is_refused(self):
        target = self.root / "elsewhere.yaml"
        target.write_text("private: untouched\n")
        (self.root / "config.yaml").symlink_to(target)
        with self.assertRaises(ValueError):
            configure.configure(self.root, render("config.yaml.j2"))
        self.assertEqual(target.read_text(), "private: untouched\n")

    @unittest.skipUnless(shutil.which("rsync"), "rsync is required")
    def test_seed_excludes_private_files_and_preserves_newer_remote_work(self):
        source, destination = self.root / "source", self.root / "destination"
        source.mkdir()
        destination.mkdir()
        (source / "AGENTS.md").write_text("instructions")
        (source / ".git").mkdir()
        (source / ".git/HEAD").write_text("ref: refs/heads/main")
        (source / ".env").write_text("secret")
        (source / "download.pdf.part").write_text("incomplete")
        (source / "repo.partial").mkdir()
        (source / "Cargo.lock").write_text("reproducible dependency lock")
        (source / ".aws").mkdir()
        (source / ".aws/credentials").write_text("secret")
        (source / "target").mkdir()
        (source / "target/large-build").write_text("build")
        (source / "external").symlink_to(self.root / "outside")
        (source / "work.py").write_text("local old")
        (destination / "work.py").write_text("server new")
        (destination / "result.json").write_text("server result")
        self.assertTrue(sync_workspace.sync(f"{source}/", f"{destination}/", ROLE / 'files/workspace.exclude'))
        self.assertEqual((destination / "AGENTS.md").read_text(), "instructions")
        self.assertTrue((destination / ".git/HEAD").exists())
        for excluded in [".env", ".aws", "target", "external", "download.pdf.part", "repo.partial"]:
            self.assertFalse((destination / excluded).exists())
        self.assertEqual((destination / 'Cargo.lock').read_text(), 'reproducible dependency lock')
        self.assertEqual((destination / "work.py").read_text(), "server new")
        self.assertEqual((destination / "result.json").read_text(), "server result")

    def test_service_runs_as_user_without_login_or_model_dependency(self):
        unit = render("hermes-remote.service.j2")
        self.assertIn("User=tester\n", unit)
        self.assertIn("WantedBy=multi-user.target", unit)
        self.assertIn("Restart=always", unit)
        self.assertIn("HERMES_DASHBOARD_SESSION_TOKEN=file:", unit)
        self.assertNotIn("--ssh-session-token", unit)
        self.assertIn("WorkingDirectory=/srv/hermes/workspace/xiaobots\n", unit)
        self.assertIn("/srv/hermes/workspace/xiaobots/.venv/bin", unit)


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.old = self.root / "xiaobots"
        self.repo = self.root / "repo"

    def checkout(self, path):
        path.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=path, check=True)
        subprocess.run(["git", "remote", "add", "origin", "git@github.com:self-drive-garage/xiaobots.git"],
                       cwd=path, check=True)
        (path / "work").write_text("tracked")
        subprocess.run(["git", "add", "work"], cwd=path, check=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                        "-c", "commit.gpgsign=false", "commit", "-qm", "fixture"], cwd=path, check=True)

    def test_new_workspace_never_gets_a_legacy_link(self):
        self.assertEqual(workspace_layout.prepare(self.root), "seed")
        self.checkout(self.repo)
        self.assertEqual(workspace_layout.prepare(self.root), "ready")
        self.assertFalse(self.old.is_symlink())

    def test_workspace_inside_git_is_refused(self):
        (self.root / ".git").mkdir()
        for path in [self.root, self.root / "nested"]:
            with self.assertRaisesRegex(ValueError, "outside Git"):
                workspace_layout.prepare(path)

    def test_migration_preserves_local_work_and_reapply_never_reseeds(self):
        self.checkout(self.old)
        (self.old / "work").write_text("uncommitted")
        (self.old / "notes").write_text("untracked")
        original = self.old.stat().st_ino
        self.assertEqual(workspace_layout.prepare(self.root, check=True), "migrate")
        self.assertFalse(self.repo.exists())
        with patch.object(workspace_layout, "gateway_state", return_value="active"):
            with self.assertRaisesRegex(ValueError, "stop hermes-remote"):
                workspace_layout.prepare(self.root)
        self.assertFalse(self.repo.exists())
        with patch.object(workspace_layout, "gateway_state", return_value="inactive"):
            self.assertEqual(workspace_layout.prepare(self.root), "migrate")
        self.assertEqual(self.repo.stat().st_ino, original)
        self.assertEqual(self.old.readlink(), Path("repo"))
        self.assertEqual((self.old / "work").read_text(), "uncommitted")
        self.assertEqual((self.repo / "notes").read_text(), "untracked")
        self.assertEqual(workspace_layout.prepare(self.root), "ready")

    def test_conflicting_or_unmanaged_checkout_is_refused(self):
        self.checkout(self.old)
        self.repo.mkdir()
        with self.assertRaisesRegex(ValueError, "Both"):
            workspace_layout.prepare(self.root)
        self.repo.rmdir()
        subprocess.run(["git", "remote", "set-url", "origin", "https://example.org/another.git"],
                       cwd=self.old, check=True)
        with self.assertRaisesRegex(ValueError, "unmanaged"):
            workspace_layout.prepare(self.root)
        self.assertEqual((self.old / "work").read_text(), "tracked")
        self.assertFalse(self.repo.exists())

    def test_refuse_symlinks_and_dangling_compatibility_link(self):
        for link, target in [(self.old, "repo"), (self.old, "."), (self.repo, "missing")]:
            with self.subTest(link=link, target=target):
                link.symlink_to(target)
                with self.assertRaises(ValueError):
                    workspace_layout.prepare(self.root)
                link.unlink()
        self.old.mkdir()
        (self.old / ".git").symlink_to("elsewhere")
        with self.assertRaisesRegex(ValueError, "standalone"):
            workspace_layout.prepare(self.root)


class AuthTests(unittest.TestCase):
    def setUp(self):
        self.accept_wrong = False
        self.model_id, self.context = "mistralai/NemoChonk-Flash-422B-A24B-Preview", 65536
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                authorized = self.headers.get("Authorization") == "Bearer correct-token"
                code = 200 if authorized or owner.accept_wrong else 401
                self.send_response(code)
                self.end_headers()
                body = ({"data": [{"id": owner.model_id, "max_model_len": owner.context}]}
                        if self.path == "/v1/models" else {"provider": "session-token"})
                self.wfile.write(json.dumps(body).encode())

        server = HTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.token = Path(temporary.name) / "token"
        self.token.write_text("correct-token\n")
        self.url = f"http://127.0.0.1:{server.server_port}"

    def test_deployment_check_requires_authentication(self):
        verify.gateway(self.url, self.token)
        self.accept_wrong = True
        with self.assertRaises(ValueError):
            verify.gateway(self.url, self.token)

    def test_model_check_rejects_wrong_model_or_insufficient_context(self):
        url = self.url + "/v1/models"
        verify.model(url, self.token, self.model_id, 65536)
        with self.assertRaises(ValueError):
            verify.model(url, self.token, "different-model", 65536)
        with self.assertRaises(ValueError):
            verify.model(url, self.token, self.model_id, 1_048_576)


if __name__ == "__main__":
    unittest.main()
