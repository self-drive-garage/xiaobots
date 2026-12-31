"""Offline tests for the GLM snapshot, launcher and private endpoint."""

import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import PropertyMock, patch

from jinja2 import Environment, StrictUndefined
from ruamel.yaml import YAML

ROLE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROLE / "files"), str(ROLE.parent / "mistral_model/files")]
import health
import snapshot


class GLM54Test(unittest.TestCase):
    def test_pinned_manifest(self):
        files = [line.split() for line in snapshot.CHECKSUMS.read_text().splitlines()]
        names = {name for _, _, name in files}
        self.assertEqual(len(names), len(files))
        self.assertTrue({snapshot.INDEX, "config.json", "tokenizer.json", "chat_template.jinja", "LICENSE"} <= names)
        self.assertEqual({name for name in names if name.endswith(".safetensors")},
                         {f"model-{n:05d}-of-00142.safetensors" for n in range(1, 143)})
        self.assertEqual(sum(int(size) for _, size, n in files if n.endswith(".safetensors")), 756_945_709_348)

    def test_resume_and_receipt(self):
        calls = []
        shards = [f"model-{n}.safetensors" for n in range(142)]

        def provision(root, item, url):
            self.assertIn("/" + snapshot.REVISION + "/", url)
            name = item["path"]
            calls.append(name)
            path = root / name
            if name == snapshot.INDEX:
                path.write_text(json.dumps({"weight_map": dict(enumerate(shards))}))
            else:
                path.write_text("ok")
            return name, snapshot.fingerprint(path)

        with tempfile.TemporaryDirectory() as tmp, patch.object(snapshot, "provision", provision):
            root = Path(tmp) / "model"
            root.mkdir()
            manifest = Path(tmp) / "checksums"
            manifest.write_text("".join("a" * 64 + " 2 " + n + "\n" for n in [*shards, snapshot.INDEX]))
            with patch.object(snapshot, "CHECKSUMS", manifest), patch.object(snapshot.shutil, "disk_usage") as disk:
                disk.return_value.free = 64 * 1024**3
                self.assertTrue(snapshot.stage(root))
                self.assertFalse(snapshot.stage(root))
                self.assertEqual(len(calls), 143)
                (root / shards[0]).write_text("changed")
                self.assertTrue(snapshot.stage(root))
                self.assertEqual(calls[143:], [shards[0]])
                (root / "unexpected").symlink_to(manifest)
                with self.assertRaises(ValueError):
                    snapshot.stage(root)

    def test_launcher(self):
        env = Environment(undefined=StrictUndefined)
        env.filters["quote"] = shlex.quote
        values = YAML().load(ROLE / "defaults/main.yml")
        script = env.from_string((ROLE / "templates/serve.sh.j2").read_text()).render(
            **values, glm54_runtime="xiaobots/glm54:test")
        subprocess.run(["/bin/bash", "-n"], input=script, text=True, check=True)
        self.assertIn("--host 127.0.0.1 --port 8001", script)
        self.assertIn("--pp-size 3 --pp-stage-tp-sizes 2 4 2", script)
        self.assertIn("--quantization modelopt_fp4", script)
        self.assertIn("--context-length " + str(values["glm54_context_length"]), script)
        self.assertIn("/srv/glm54/model:/model:ro", script)
        self.assertNotIn("--api-key", script)
        self.assertNotIn("--trust-remote-code", script)

    def test_health_rejects_unauthenticated_or_stale_services(self):
        with patch.object(health.subprocess, "call", return_value=0), patch.object(Path, "exists", return_value=True), \
             patch.object(Path, "read_text", return_value="token"), patch.object(health.http.client, "HTTPConnection") as client:
            response = client.return_value.getresponse.return_value
            for status, model, rc in [([200], "glm", 2), ([401, 200], "old", 2), ([401, 200], "glm", 0),
                                      ([503], "glm", 1)]:
                response.read.return_value = json.dumps({"data": [{"id": model, "max_model_len": 16384}]})
                type(response).status = PropertyMock(side_effect=status)
                self.assertEqual(health.check(8001, "glm", "key", 16384), rc)
