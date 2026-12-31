"""Exercise loop-only provisioning from small, pre-staged shard fixtures."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROLE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROLE / "files"), str(ROLE.parent / "mistral_model/files")]
import snapshot


class LoopSnapshotTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name)
        self.root = base / "model"
        self.partial = self.root / ".partial"
        self.partial.mkdir(parents=True)
        self.worker_index = base / "loop.index.json"
        self.shards = [f"model-{i:05d}-of-00142.safetensors" for i in range(1, 143)]
        self.weights = {f"model.language_model.layers.{i % 79}.param{i}": shard
                        for i, shard in enumerate(self.shards)}
        for cycle in range(2):
            for param in ("weight", "bias"):
                self.weights[f"loop_region_gate_1_{cycle}.{param}"] = self.shards[0]
        self.index = json.dumps({"weight_map": self.weights}).encode()
        manifest = base / "checksums.txt"
        files = {name: name.encode() for name in [*self.shards, "config.json", "tokenizer.json"]}
        files[snapshot.INDEX] = self.index
        with manifest.open("w") as stream:
            for name, data in files.items():
                (self.partial / name).write_bytes(data)
                stream.write(f"{hashlib.sha256(data).hexdigest()} {len(data)} {name}\n")
        self.enterContext(patch.object(snapshot, "CHECKSUMS", manifest))
        self.enterContext(patch("urllib.request.build_opener", side_effect=AssertionError("offline")))

    def test_worker_and_full_snapshot(self):
        self.assertTrue(snapshot.stage(self.root, loop_only=True))
        expected = {self.shards[0], *self.shards[26:54], *self.shards[105:133]}
        self.assertEqual({p.name for p in self.root.glob("*.safetensors")}, expected)
        self.assertEqual((self.root / snapshot.INDEX).read_bytes(), self.index)
        self.assertTrue((self.root / "tokenizer.json").is_file())
        self.assertTrue((self.root / "config.json").is_file())
        worker = json.loads(self.worker_index.read_text())["weight_map"]
        self.assertEqual(worker, {k: v for k, v in self.weights.items() if v in expected})
        self.assertFalse(snapshot.stage(self.root, loop_only=True))
        self.worker_index.write_text("{}")
        self.assertTrue(snapshot.stage(self.root, loop_only=True))
        self.assertEqual(json.loads(self.worker_index.read_text())["weight_map"], worker)
        self.assertTrue(snapshot.stage(self.root))
        self.assertEqual({p.name for p in self.root.glob("*.safetensors")}, set(self.shards))
        self.assertFalse(snapshot.stage(self.root))

    def test_recheck_changed_shard_and_original_index(self):
        snapshot.stage(self.root, loop_only=True)
        for name in [self.shards[26], snapshot.INDEX]:
            path = self.root / name
            before = path.read_bytes()
            path.write_bytes(b"x" * len(before))
            with self.assertRaisesRegex(ValueError, "failed verification"):
                snapshot.stage(self.root, loop_only=True)
            path.write_bytes(before)

    def test_missing_gate_or_layer(self):
        for key in ["loop_region_gate_1_1.bias", "model.language_model.layers.26."]:
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                snapshot.loop_shards({k: v for k, v in self.weights.items() if not k.startswith(key)})
