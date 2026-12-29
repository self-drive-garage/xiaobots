"""Offline checks for both published snapshots, the rank commands and node-local cleanup."""
import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

import jinja2
import yaml

ROLE = Path(__file__).resolve().parents[1]
DEFAULTS = yaml.safe_load((ROLE / "defaults/main.yml").read_text())
VARS = yaml.safe_load((ROLE / "vars/main.yml").read_text())


class SnapshotTest(unittest.TestCase):
    def test_complete_pinned_snapshots(self):
        expected = {
            "nvfp4": ("nvidia/Kimi-K3.1-Pro-NVFP4", 1605125645632),
            "mxfp4": ("moonshotai/Kimi-K3.1-Pro", 1561293160568),
        }
        for variant, (name, size) in expected.items():
            with self.subTest(variant=variant):
                manifest = json.loads((ROLE / f"files/{variant}.json").read_text())
                self.assertEqual(manifest["repository"], name)
                self.assertRegex(manifest["revision"], r"^[0-9a-f]{40}$")
                files = {f["path"]: f for f in manifest["files"]}
                self.assertEqual(len(files), len(manifest["files"]))
                self.assertEqual(manifest["total_bytes"], sum(f["size"] for f in files.values()))
                self.assertTrue({"config.json", "model.safetensors.index.json", "tokenization_kimi.py",
                                 "tiktoken.model", "encoding_k3.py", "tokenizer_config.json"} <= files.keys())
                shards = {p for p in files if p.endswith(".safetensors")}
                self.assertEqual(shards, {f"model-{i:05d}-of-000096.safetensors" for i in range(1, 97)})
                self.assertEqual(sum(files[p]["size"] for p in shards), size)
                self.assertEqual(manifest["weight_file_bytes"], size)
                for path in shards:
                    self.assertEqual(files[path]["algorithm"], "sha256")
                    self.assertRegex(files[path]["digest"], r"^[0-9a-f]{64}$")


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.lock = self.folder / "lock"
        self.env = {**os.environ, "KIMI_LOCK": str(self.lock), "PATH": f"{self.folder}:{os.environ['PATH']}"}
        for name, code in {
            "systemctl": """
                case "$1" in
                  is-active) cat state; [[ $(cat state) == active ]] || exit 3 ;;
                  stop) echo inactive > state; echo stop >> log ;;
                  start) test ! -e lock || exit 2; echo active > state; echo start >> log ;;
                esac""",
            "nvidia-smi": "cat users",
            "docker": """
                case "$1" in
                    top) echo '  PID'; echo '  1123' ;;
                    rm) echo "$*" >> log ;;
                    run) printf '%s\\0' "$@" > args ;;
                esac""",
            "engine": 'echo cid > "$1"; echo "run while $(cat state)" >> log; exit 7',
            "sleep": "exit 0",
            "awk": "echo 2000000000",
            "id": "echo 123",
        }.items():
            path = self.folder / name
            path.write_text("#!/bin/bash\n" + code + "\n")
            path.chmod(0o755)
        for name, content in {"state": "active", "log": "", "users": ""}.items():
            (self.folder / name).write_text(content)

    def session(self, *args, expected=0):
        result = subprocess.run(["bash", ROLE / "files/session.sh", *args], env=self.env,
                                cwd=self.folder, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, expected, result.stderr)
        return (self.folder / "log").read_text().splitlines()

    def test_failed_launch_restores_endpoint_once(self):
        self.session("start", "./engine", expected=7)
        for _ in range(2):
            self.assertEqual(self.session("release"), ["stop", "run while inactive", "rm --force cid", "start"])
            self.assertFalse(self.lock.exists())

    def test_worker_stays_off(self):
        (self.folder / "state").write_text("inactive")
        self.session("start", "./engine", expected=7)
        self.assertEqual(self.session("release"), ["run while inactive", "rm --force cid"])

    def test_training_lock_is_preserved(self):
        self.lock.mkdir()
        self.session("check", "20", expected=1)
        self.session("start", "./engine", expected=1)
        self.assertEqual(self.session("release"), [])
        self.assertTrue(self.lock.is_dir())

    def test_only_managed_pids_can_be_paused(self):
        (self.folder / "users").write_text("1123")
        self.session("check", "20")
        (self.folder / "users").write_text("1123\n123")
        self.session("check", "20", expected=1)
        self.session("start", "./engine", expected=1)
        self.assertEqual(self.session("release"), ["stop", "start"])

    def test_interactive_runtime_limit(self):
        template = jinja2.Template((ROLE / "templates/kimi-review.service.j2").read_text())
        for hours, limit in [(DEFAULTS["kimi_session_hours"], "4h"), ("8", "8h"), ("0", "infinity")]:
            self.assertIn(f"RuntimeMaxSec={limit}\n", template.render(kimi_session_hours=hours))

    def test_rendered_commands(self):
        env = jinja2.Environment(trim_blocks=True, undefined=jinja2.StrictUndefined)
        env.filters["quote"] = shlex.quote
        template = env.from_string((ROLE / "templates/engine.sh.j2").read_text())
        hosts = {"blackwells1": {"deepseek_node_ip": "10.0.0.1"}, "blackwells0": {"deepseek_node_ip": "10.0.0.2"}}
        for rank, host in enumerate(hosts):
            for weights, backend in [("nvfp4", "cutlass"), ("mxfp4", "marlin"), ("mxfp4", "hyperflare")]:
                manifest = json.loads((ROLE / f"files/{weights}.json").read_text())
                inputs = dict(DEFAULTS, **VARS)
                inputs.update(kimi_rank=rank, inventory_hostname=host, hostvars=hosts,
                              kimi_manifest=manifest, kimi_weights=weights, **hosts[host])
                if backend == "hyperflare":
                    inputs.update(kimi_backend=backend, kimi_hyperflare_image="xiaobots/kimi-hyperflare:test")
                inputs["kimi_model_dir"] = env.from_string(VARS["kimi_model_dir"]).render(inputs)
                script = template.render(inputs)
                subprocess.run(["bash", "-c", script, "engine", "file.cid"], cwd=self.folder,
                               env=self.env, check=True)
                args = (self.folder / "args").read_text().split("\0")
                inner = args[args.index("-ec") + 1]
                subprocess.run(["bash", "-n"], input=inner, text=True, check=True)
                self.assertIn("--network=host", args)
                self.assertIn(f"/srv/kimi/{manifest['revision']}:/model:ro", args)
                self.assertEqual("/etc/deepseek/api-key:/run/secrets/key:ro" in args, rank == 0)
                self.assertIn(f"--node-rank={rank}", inner)
                self.assertIn(f"--node-rank {rank}", inner)
                self.assertIn("--master-addr 10.0.0.1", inner)
                self.assertIn("--tensor-parallel-size 8 --pipeline-parallel-size 2", inner)
                if backend == "hyperflare":
                    self.assertIn("xiaobots/kimi-hyperflare:test", args)
                    self.assertIn("VLLM_PP_LAYER_PARTITION=47,46", args)
                    self.assertIn("VLLM_KIMI_K3_GEMM_AR=0", args)
                    self.assertIn("PYTORCH_ALLOC_CONF=expandable_segments:True", args)
                    self.assertIn("--max-model-len 131072", inner)
                    self.assertIn("--kv-cache-memory-bytes 1610612736", inner)
                    for length, size in [(32768, 512), (65536, 1024), (131072, 1536),
                                         (131073, 768), (250000, 768), (262144, 768),
                                         (262145, 1536), (500000, 1536), (524288, 1536)]:
                        launch = template.render(inputs, kimi_context_length=length)
                        self.assertIn(f"--max-model-len {length}", launch)
                        self.assertIn(f"--kv-cache-memory-bytes {size * 1048576}", launch)
                        self.assertNotIn("offload", launch)
                        self.assertIn("--max-num-seqs 1 --max-num-batched-tokens 64", launch)
                        if length <= 131072:
                            self.assertNotIn("--decode-context-parallel-size", launch)
                        else:
                            self.assertIn("--decode-context-parallel-size 4 --dcp-comm-backend ag_rs", launch)
                            self.assertIn("--attention-config.sparse_mla_force_mqa true", launch)
                            self.assertIn("--attention-config.sparse_mla_shard_q false", launch)
                            self.assertIn("VLLM_USE_DIRECT_DCP_A2A=0", launch)
                            self.assertIn("--kda-prefill-backend triton", launch)
                    self.assertIn("--kda-prefill-backend triton", inner)
                    self.assertNotIn("--gpu-memory-utilization", inner)
                    self.assertIn("python3 /opt/hyperflare/probe.py", inner)
                    self.assertNotIn("offload", inner)
                    self.assertNotIn("--moe-backend", inner)
                else:
                    self.assertNotIn("--decode-context-parallel-size", inner)
                    self.assertIn(f"--moe-backend {backend}", inner)
                    self.assertIn("--cpu-offload-params w13_weight w2_weight", inner)
                self.assertEqual("--host 127.0.0.1 --port 8001" in inner, rank == 0)
                self.assertEqual("--enable-auto-tool-choice --tool-call-parser kimi_k3" in inner, rank == 0)
                self.assertEqual("--headless" in inner, rank == 1)
                self.assertNotIn("--api-key", inner)
