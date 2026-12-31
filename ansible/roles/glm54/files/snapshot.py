"""Stage the pinned public GLM-5.4 block-FP8 release using the existing resumable downloader."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from download_model import fingerprint, provision

MODEL = "zai-org/GLM-5.4-FP8"
REVISION = "71be587564e3239426c8e2aa674a4aae3b70006b"
CHECKSUMS = Path(__file__).with_name("checksums.txt")
INDEX = "model.safetensors.index.json"


def stage(directory):
    manifest = CHECKSUMS.read_bytes()
    items = {}
    for line in manifest.decode().splitlines():
        digest, size, name = line.split()
        if Path(name).name != name or name.startswith(".") or name in items:
            raise ValueError(f"Invalid manifest entry {name}")
        items[name] = dict(path=name, size=int(size), digest=digest,
                           algorithm="sha256" if len(digest) == 64 else "git-blob-sha1")
    partial, receipt = directory / ".partial", directory / ".verified"
    for path in directory.iterdir():
        if path.is_symlink() or not (path == partial and path.is_dir() or
                                    path.is_file() and (path == receipt or path.name in items)):
            raise ValueError(f"Unexpected checkpoint entry {path.name}")
    partial.mkdir(mode=0o700, exist_ok=True)
    key = hashlib.sha256(manifest).hexdigest()
    cached = json.loads(receipt.read_text()) if receipt.exists() else {}
    pending, verified = [], {}
    remaining = 0
    for name, item in items.items():
        final, part = directory / name, partial / name
        if part.is_symlink():
            raise ValueError(f"Unsafe partial {name}")
        if final.is_file() and cached.get("manifest") == key and cached.get(name) == fingerprint(final):
            verified[name] = cached[name]
            continue
        pending.append(item)
        if not final.exists():
            remaining += item["size"] - (part.stat().st_size if part.exists() else 0)
    if remaining and shutil.disk_usage(directory).free < remaining + 32 * 1024**3:
        raise ValueError("Insufficient storage for GLM-5.4 with 32 GiB reserve")
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
    with ThreadPoolExecutor(max_workers=12) as pool:
        verified.update(pool.map(lambda item: provision(directory, item, url), pending))
    index = json.loads((directory / INDEX).read_text())
    shards = {n for n in items if n.endswith(".safetensors")}
    if len(shards) != 142 or set(index["weight_map"].values()) != shards:
        raise ValueError("Unexpected GLM-5.4 shard index")
    if pending:
        tmp = partial / "receipt"
        tmp.write_text(json.dumps(dict(verified, manifest=key)))
        tmp.replace(receipt)
    return bool(pending)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print("changed" if stage(root) else "verified")
