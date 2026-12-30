"""Exercise profile publication in a throwaway Hermes home."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from jinja2 import Environment, StrictUndefined
from ruamel.yaml import YAML


ROLE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("flash_profile", ROLE / "files/profile.py")
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)


def render(port=18085):
    env = Environment(undefined=StrictUndefined)
    env.filters["to_json"] = json.dumps
    return env.from_string((ROLE / "templates/config.yaml.j2").read_text()).render(
        flash_mac_port=port, flash_mac_context=65536, flash_mac_workspace="/Users/test/My workspace")


class ProfileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.profiles = self.home / "profiles"
        self.local = self.profiles / "mistral-flash-local"
        self.config = self.local / "config.yaml"

    def test_shared_remote_flash_settings(self):
        env = Environment(undefined=StrictUndefined)
        env.filters["to_json"] = json.dumps
        yaml = YAML()
        pins = yaml.load(ROLE.parents[1] / "group_vars/all.yml")
        remote_template = ROLE.parent / "hermes_remote/templates/config.yaml.j2"
        remote = yaml.load(env.from_string(remote_template.read_text()).render(
            **pins, hermes_remote_workspace="/remote", hermes_remote_port=9120, ansible_host="remote"))
        local = yaml.load(render())
        for key in ("compression", "sessions"):
            self.assertEqual(local[key], remote[key])
        for key in ("api_mode", "provider"):
            self.assertEqual(local["model"][key], remote["model"][key])
        self.assertEqual(local["terminal"]["backend"], remote["terminal"]["backend"])

        def capabilities(doc):
            name = doc["model"]["default"]
            settings = doc["providers"]["mistral-flash"]["models"][name].copy()
            settings.pop("context_length")
            return settings, doc["agent"]["reasoning_overrides"][name]

        self.assertEqual(capabilities(local), capabilities(remote))

    def test_preflight_never_creates_or_updates_the_profile(self):
        self.assertTrue(profile.install(self.home, render(), check=True))
        self.assertFalse(self.profiles.exists())
        profile.install(self.home, render())
        self.assertFalse(profile.install(self.home, render(), check=True))
        self.assertTrue(profile.install(self.home, render(18086), check=True))
        self.assertEqual(self.config.read_text(), profile.managed_config(render()))

    def test_local_routing(self):
        doc = YAML().load(render())
        model = doc["model"]
        self.assertEqual(model["provider"], "custom:mistral-flash")
        self.assertEqual(model["default"], "mistral-5-flash")
        self.assertEqual(list(doc["providers"]), ["mistral-flash"])
        provider = doc["providers"]["mistral-flash"]
        self.assertEqual(provider["default_model"], model["default"])
        for entry in (model, provider):
            self.assertEqual(entry["base_url"], "http://127.0.0.1:18085/v1")
            self.assertEqual(entry["api_mode"], "chat_completions")
            self.assertFalse({"key_env", "api_key"} & entry.keys())
        details = provider["models"][model["default"]]
        self.assertEqual(details["context_length"], model["context_length"])
        self.assertEqual(model["context_length"], 65536)
        self.assertTrue(details["supports_tools"])
        self.assertFalse(details["supports_vision"])
        self.assertEqual(doc["agent"]["reasoning_overrides"], {model["default"]: "low"})
        self.assertEqual(doc["compression"], {"enabled": True, "prepare_ahead": False, "threshold": 0.80})
        self.assertEqual(doc["approvals"]["mode"], "manual")
        self.assertEqual(doc["terminal"], {"backend": "local", "cwd": "/Users/test/My workspace"})
        self.assertFalse(doc["fallback_providers"])
        self.assertFalse({"gateway", "webapp", "fallback_model"} & doc.keys())

    def test_idempotent_update_preserves_selection_and_sessions(self):
        other = self.profiles / "marine-robotics"
        other.mkdir(parents=True)
        previous = (self.home / "active_profile", self.home / "config.yaml", other / ".env", other / "state.db")
        for path in previous:
            path.write_text("untouched")
        self.assertTrue(profile.install(self.home, render()))
        self.assertEqual(self.local.stat().st_mode & 0o777, 0o700)
        self.assertEqual(self.config.stat().st_mode & 0o777, 0o600)
        self.assertEqual(list(self.local.iterdir()), [self.config])
        (self.local / "state.db").write_text("session")
        self.assertFalse(profile.install(self.home, render()))
        self.assertTrue(profile.install(self.home, render(18086)))
        self.assertEqual(YAML().load(self.config)["model"]["base_url"], "http://127.0.0.1:18086/v1")
        self.assertEqual((self.local / "state.db").read_text(), "session")
        for path in previous:
            self.assertEqual(path.read_text(), "untouched")

    def test_first_use_plugin_settings_survive_reapply_and_update(self):
        profile.install(self.home, render() + "\n")
        extra = "plugins:\n  enabled: [google]\n_default_plugins_installed: [google]\n"
        self.config.write_text(self.config.read_text() + extra)
        self.assertFalse(profile.install(self.home, render()))
        self.assertTrue(profile.install(self.home, render(18086)))
        self.assertTrue(self.config.read_text().endswith(extra))
        self.config.write_text(self.config.read_text() + "fallback_providers: [other]\n")
        with self.assertRaises(ValueError):
            profile.install(self.home, render())

    def test_refuse_collisions_and_manual_edits(self):
        self.local.mkdir(parents=True)
        with self.assertRaises(ValueError):
            profile.install(self.home, render())
        for content in ("user: config", profile.managed_config(render()) + "\nuser: edited"):
            self.config.write_text(content)
            with self.assertRaises(ValueError):
                profile.install(self.home, render())
            self.assertEqual(self.config.read_text(), content)

    def test_refuse_redirects_and_tombstones(self):
        self.local.mkdir(parents=True)
        elsewhere = self.home / "other"
        elsewhere.write_text("untouched")
        self.config.symlink_to(elsewhere)
        with self.assertRaises(ValueError):
            profile.install(self.home, render())
        self.assertEqual(elsewhere.read_text(), "untouched")
        self.config.unlink()
        self.local.rmdir()
        self.local.symlink_to(self.home)
        with self.assertRaises(ValueError):
            profile.install(self.home, render())
        self.local.unlink()
        deleted = self.profiles / ".deleted"
        deleted.mkdir()
        (deleted / self.local.name).touch()
        with self.assertRaises(ValueError):
            profile.install(self.home, render())
        self.assertFalse(self.local.exists())
