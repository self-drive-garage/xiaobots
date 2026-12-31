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
        env = Environment(undefined=StrictUndefined, trim_blocks=True)
        env.filters["quote"] = shlex.quote
        values = YAML().load(ROLE / "defaults/main.yml")
        values.update(glm54_runtime="xiaobots/glm54:test", glm54_interface="ens6f0np0",
                      glm54_head_ip="192.0.2.1")
        template = env.from_string((ROLE / "templates/serve.sh.j2").read_text())
        for rank in (0, 1):
            script = template.render(**values, glm54_node_rank=rank)
            subprocess.run(["/bin/bash", "-n"], input=script, text=True, check=True)
            command = script.split("exec docker run", 1)[1].replace("\\\n", "").strip()
            self.assertNotIn("\n", command)
            self.assertIn("--host 127.0.0.1 --port 8001 --served-model-name GLM-5.4-FP8", command)
            self.assertIn(f"--nnodes 2 --node-rank {rank} --dist-init-addr 192.0.2.1:29490", command)
            self.assertIn("NCCL_SOCKET_IFNAME==ens6f0np0", command)
            self.assertIn("--pp-size 3 --pp-stage-tp-sizes 4 8 4", command)
            self.assertIn("--quantization fp8", command)
            self.assertNotIn("modelopt", command)
            self.assertIn("--max-total-tokens 532480", command)
            self.assertIn("--context-length 524288", command)
            self.assertIn("/srv/glm54/model:/model:ro", command)
            self.assertEqual("loop.index.json:/model/model.safetensors.index.json:ro" in command, rank == 1)
            self.assertNotIn("--api-key", script)
            self.assertNotIn("--trust-remote-code", script)

    def test_worker_health_is_local_and_does_not_use_the_api_key(self):
        with patch.object(health.subprocess, "call", return_value=0), patch.object(Path, "exists", return_value=True), \
             patch.object(health.http.client, "HTTPConnection") as client:
            for status, rc in [(503, 1), (200, 0)]:
                client.return_value.getresponse.return_value.status = status
                self.assertEqual(health.check(8001, "glm", "unused", 524288, "1"), rc)
                client.return_value.request.assert_called_with("GET", "/health", headers={})

    def test_health_rejects_unauthenticated_or_stale_services(self):
        with patch.object(health.subprocess, "call", return_value=0), patch.object(Path, "exists", return_value=True), \
             patch.object(Path, "read_text", return_value="token"), patch.object(health.http.client, "HTTPConnection") as client:
            response = client.return_value.getresponse.return_value
            for status, model, rc in [([200], "glm", 2), ([401, 200], "old", 2), ([401, 200], "glm", 0),
                                      ([503], "glm", 1)]:
                response.read.return_value = json.dumps({"data": [{"id": model, "max_model_len": 16384}]})
                type(response).status = PropertyMock(side_effect=status)
                self.assertEqual(health.check(8001, "glm", "key", 16384), rc)
