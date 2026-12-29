"""Test configuration and launchd behavior without running a login service."""
import importlib.util
import json
import os
from pathlib import Path
import plistlib
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from jinja2 import Environment, StrictUndefined
from ruamel.yaml import YAML


ROLE = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROLE / "files" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


profile = load("profile")
tunnel = load("tunnel")
SERVER = "tester@gpu.example"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
DIRECT = dict(name="blackwells1", local=18081, remote=8000, model=MODEL, log="ssh.log")
RAG = dict(name="rivah", local=18083, remote=18083, model="deepseek-rag", log="rag.log")


class RouteTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = self.root / "config.yaml"
        env = Environment(undefined=StrictUndefined, trim_blocks=True)
        env.filters["to_json"] = json.dumps
        self.patch = env.from_string((ROLE / "templates/managed-config.yaml.j2").read_text()).render(
            hermes_client_tunnels=[DIRECT, RAG], hermes_client_context_length=131072)

    def test_kimi_is_an_additive_independent_provider(self):
        play, = YAML().load(ROLE.parents[1] / "hermes-kimi.yml")
        defaults = YAML().load(ROLE.parent / "kimi/defaults/main.yml")
        route, = play["vars"]["hermes_client_tunnels"]
        env = Environment(undefined=StrictUndefined, trim_blocks=True)
        env.filters["to_json"] = json.dumps
        route.update(remote=defaults["kimi_api_port"], context_length=defaults["kimi_context_length"])
        agent = tunnel.config(SERVER, self.root, route)
        self.assertEqual(agent["Label"], "com.samehm.hermes.kimi-tunnel")
        self.assertIn("127.0.0.1:18082:127.0.0.1:8001", agent["ProgramArguments"])
        template = env.from_string((ROLE / "templates/kimi-config.yaml.j2").read_text())
        patch_text = template.render(hermes_client_tunnels=[route])
        self.cfg.write_text("""model: {provider: 'custom:legion', default: existing}
providers:
  legion: {base_url: 'https://other.example/v1'}
agent:
  reasoning_overrides: {existing: low}
auxiliary:
  compression: {provider: 'custom:legion'}
""")
        self.assertTrue(profile.update(self.cfg, patch_text))
        doc = YAML().load(self.cfg)
        self.assertEqual(doc["model"], {"provider": "custom:legion", "default": "existing"})
        self.assertEqual(doc["providers"]["legion"]["base_url"], "https://other.example/v1")
        self.assertEqual(doc["auxiliary"]["compression"]["provider"], "custom:legion")
        kimi = doc["providers"]["kimi"]
        model = "moonshotai/Kimi-K3.1-Pro"
        self.assertEqual(kimi["base_url"], "http://127.0.0.1:18082/v1")
        self.assertEqual(kimi["api_mode"], "chat_completions")
        self.assertEqual(kimi["key_env"], "XIAOBOTS_DEEPSEEK_API_KEY")
        self.assertEqual(kimi["default_model"], model)
        self.assertEqual(kimi["models"][model], {
            "context_length": 131072, "supports_tools": True, "supports_vision": False,
            "supports_reasoning": True, "reasoning_efforts": ["low", "high", "max"],
        })
        self.assertEqual(doc["agent"]["reasoning_overrides"], {"existing": "low", model: "high"})
        self.assertFalse(profile.update(self.cfg, patch_text))
        self.assertTrue(profile.update(self.cfg, self.patch))
        self.assertEqual(YAML().load(self.cfg)["providers"]["kimi"], kimi)

    def test_fresh_profile_and_repeat(self):
        self.assertTrue(profile.update(self.cfg, self.patch))
        doc = YAML().load(self.cfg)
        self.assertEqual(doc["model"]["default"], MODEL)
        self.assertEqual(doc["model"]["provider"], "custom:blackwells1")
        self.assertEqual(doc["model"]["context_length"], 131072)
        self.assertEqual(doc["providers"]["rivah"]["default_model"], "deepseek-rag")
        self.assertEqual(doc["providers"]["rivah"]["base_url"], "http://127.0.0.1:18083/v1")
        self.assertTrue(all(v["model"] == MODEL and v["provider"] == "custom:blackwells1"
                            and v["key_env"] == "XIAOBOTS_DEEPSEEK_API_KEY"
                            for v in doc["auxiliary"].values()))
        self.assertEqual(self.cfg.stat().st_mode & 0o777, 0o600)
        before = self.cfg.stat().st_mtime_ns
        self.assertFalse(profile.update(self.cfg, self.patch))
        self.assertEqual(self.cfg.stat().st_mtime_ns, before)

    def test_preserves_user_routes_comments_and_flags(self):
        self.cfg.write_text("""# user settings
_config_version: 57
providers:
  other: {model: custom}
  blackwells1:
    base_url: http://127.0.0.1:18081/v1
    models: {old: {}}
auxiliary:
  title_generation:
    enabled: false
terminal:
  cwd: ./my_project
""")
        self.assertTrue(profile.update(self.cfg, self.patch))
        doc = YAML().load(self.cfg)
        self.assertEqual(doc["_config_version"], 57)
        self.assertEqual(doc["providers"]["other"]["model"], "custom")
        self.assertEqual(list(doc["providers"]["blackwells1"]["models"]), [MODEL])
        self.assertFalse(doc["auxiliary"]["title_generation"]["enabled"])
        self.assertEqual(doc["terminal"]["cwd"], "./my_project")
        self.assertIn("# user settings", self.cfg.read_text())
        self.assertFalse(profile.update(self.cfg, self.patch))

    def test_foreign_provider_and_config_symlink_are_preserved(self):
        for field in ("base_url", "api", "url"):
            original = f"providers:\n  blackwells1:\n    {field}: https://example.invalid\n"
            self.cfg.write_text(original)
            with self.assertRaises(ValueError):
                profile.update(self.cfg, self.patch)
            self.assertEqual(self.cfg.read_text(), original)
        link = self.root / "symlink.yaml"
        link.symlink_to(self.cfg)
        with self.assertRaises(ValueError):
            profile.update(link, self.patch)
        self.assertEqual(self.cfg.read_text(), original)

    def test_launch_agent_create_and_repeat(self):
        loaded = set()

        def launchctl(argv, **kwargs):
            self.assertEqual(argv[0], "/bin/launchctl")
            if argv[1] == "print":
                return subprocess.CompletedProcess(argv, 0 if argv[2] in loaded else 113)
            self.assertEqual(argv[1], "bootstrap")
            plist = plistlib.loads(Path(argv[3]).read_bytes())
            loaded.add(f"{argv[2]}/{plist['Label']}")
            self.assertEqual(plist["ProgramArguments"][-1], SERVER)
            self.assertIn("127.0.0.1:18081:127.0.0.1:8000", plist["ProgramArguments"])
            return subprocess.CompletedProcess(argv, 0)

        with patch.object(tunnel.subprocess, "run", side_effect=launchctl):
            self.assertTrue(tunnel.ensure(self.root, SERVER, self.root, DIRECT))
            self.assertFalse(tunnel.ensure(self.root, SERVER, self.root, DIRECT))

    def test_adopt_active_alias_for_same_server(self):
        plist = tunnel.config("blackwells1", self.root, RAG)
        dest = self.root / (plist["Label"] + ".plist")
        original = plistlib.dumps(plist)
        dest.write_bytes(original)
        result = subprocess.CompletedProcess([], 0, "hostname gpu.example\nuser tester\n")
        with patch.object(tunnel.subprocess, "run", return_value=result) as run:
            self.assertFalse(tunnel.ensure(self.root, SERVER, self.root, RAG))
            self.assertEqual([args.args[0][1] for args in run.call_args_list], ["-G", "print"])
        self.assertEqual(dest.read_bytes(), original)

    def test_unrelated_launch_agent_is_preserved(self):
        target = self.root / "com.samehm.hermes.rivah-tunnel.plist"
        original = plistlib.dumps({"Label": "unrelated"})
        target.write_bytes(original)
        with self.assertRaises(ValueError):
            tunnel.ensure(self.root, SERVER, self.root, RAG)
        self.assertEqual(target.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
