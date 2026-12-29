"""Stage a public benchmark checkpoint in private storage and verify all pinned blobs."""

import argparse
import hashlib
import json
import os
import shutil
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import HOSTS, ROOT


def manifest(model):
    path = Path(__file__).with_name(f"{model}_manifest.json")
    spec = json.loads(path.read_text())
    if spec["repository"] != HOSTS[model][1]:
        raise ValueError("Model identity differs from the benchmark client")
    names = [item["path"] for item in spec["files"]]
    if len(names) != len(set(names)) or any(Path(n).name != n or n.startswith(".") for n in names):
        raise ValueError("Expected unique top-level checkpoint filenames")
    return spec


def verify(path, item):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != item["size"]:
        raise ValueError(f"Missing or invalid checkpoint file {path.name}")
    if item["algorithm"] == "sha256":
        digest = hashlib.sha256()
    elif item["algorithm"] == "git-blob-sha1":
        digest = hashlib.sha1(f"blob {item['size']}\0".encode(), usedforsecurity=False)
    else:
        raise ValueError("Unsupported checkpoint hash")
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != item["digest"]:
        raise ValueError(f"Checkpoint hash mismatch for {path.name}")


def stage(model, check_only):
    spec = manifest(model)
    folder = ROOT / "models" / model
    if folder.resolve() != folder:
        raise ValueError("Refusing symlinked model directories")
    if not check_only:
        if socket.gethostname().split(".")[0] != os.environ.get("XIAOBOTS_BENCHMARK_HOST"):
            raise ValueError(
                "Set XIAOBOTS_BENCHMARK_HOST to the approved serving machine's short hostname"
            )
        folder.mkdir(parents=True, exist_ok=True)
    names = {f["path"] for f in spec["files"]}
    for path in folder.iterdir():
        if path.is_symlink() or path.name not in names | {".cache"}:
            raise ValueError("Use a dedicated checkpoint folder without extra files")
    missing = [f for f in spec["files"] if not (folder / f["path"]).exists()]
    if missing and not check_only:
        if shutil.disk_usage(folder).free < sum(f["size"] for f in missing):
            raise ValueError("Insufficient disk space for the requested model")
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=spec["repository"],
            revision=spec["revision"],
            token=False,
            allow_patterns=[f["path"] for f in missing],
            local_dir=folder,
        )
    for item in spec["files"]:
        verify(folder / item["path"], item)
    return folder


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["flash", "qwen"])
    parser.add_argument("--check-only", action="store_true", help="verify local files offline")
    args = parser.parse_args()
    try:
        print(stage(args.model, args.check_only))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
