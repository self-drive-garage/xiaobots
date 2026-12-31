"""Stage the pinned public GLM-5.4 block-FP8 release using the existing resumable downloader."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from download_model import fingerprint, provision

MODEL = "zai-org/GLM-5.4-FP8"
REVISION = "71be587564e3239426c8e2aa674a4aae3b70006b"
CHECKSUMS = Path(__file__).with_name("checksums.txt")
INDEX = "model.safetensors.index.json"


def loop_shards(weight_map):
    # Both passes reuse the same physical tensors. The two damp gates live
    # outside the layer namespace, in a separate shard with the embeddings.
    gates = {f"loop_region_gate_1_{i}.{param}" for i in (0, 1) for param in ("weight", "bias")}
    layers = set(range(26, 54))
    found, shards = set(), set()
    for name, shard in weight_map.items():
        match = re.match(r"model\.language_model\.layers\.(\d+)\.", name)
        if match and int(match[1]) in layers:
            found.add(int(match[1]))
            shards.add(shard)
    if found != layers or not gates.issubset(weight_map):
        raise ValueError("Incomplete GLM-5.4 loop layers or damp gates")
    return shards | {weight_map[name] for name in gates}


def stage(directory, loop_only=False):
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
    verified = {}
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"

    def needs_check(name):
        final, part = directory / name, partial / name
        if part.is_symlink() or (part.exists() and not part.is_file()):
            raise ValueError(f"Unsafe partial {name}")
        if final.is_file() and cached.get("manifest") == key and cached.get(name) == fingerprint(final):
            verified[name] = cached[name]
            return False
        return True

    # Verify the original index before using it to decide what to download.
    changed = needs_check(INDEX)
    if changed:
        _, verified[INDEX] = provision(directory, items[INDEX], url)
    weights = json.loads((directory / INDEX).read_text())["weight_map"]
    shards = {n for n in items if n.endswith(".safetensors")}
    if len(shards) != 142 or set(weights.values()) != shards:
        raise ValueError("Unexpected GLM-5.4 shard index")
    required = loop_shards(weights) if loop_only else shards
    pending = []
    remaining = 0
    for name, item in items.items():
        if name == INDEX or (name in shards and name not in required) or not needs_check(name):
            continue
        pending.append(item)
        final, part = directory / name, partial / name
        if not final.exists():
            remaining += max(0, item["size"] - (part.stat().st_size if part.exists() else 0))
    if remaining and shutil.disk_usage(directory).free < remaining + 32 * 1024**3:
        raise ValueError("Insufficient storage for GLM-5.4 with 32 GiB reserve")
    with ThreadPoolExecutor(max_workers=12) as pool:
        verified.update(pool.map(lambda item: provision(directory, item, url), pending))
    if loop_only:
        # SGLang requires every shard in its index to be present. Mount this
        # derived index only inside the worker, leaving the release intact.
        target = directory.parent / "loop.index.json"
        data = json.dumps({"weight_map": {k: v for k, v in weights.items() if v in required}})
        tmp = partial / "loop.index.json"
        if target.is_symlink() or tmp.is_symlink():
            raise ValueError("Unsafe loop index path")
        if not target.exists() or target.read_text() != data:
            tmp.write_text(data)
            tmp.chmod(0o644)
            tmp.replace(target)
            changed = True
    if changed or pending:
        tmp = partial / "receipt"
        if tmp.is_symlink():
            raise ValueError("Unsafe receipt path")
        tmp.write_text(json.dumps(dict(verified, manifest=key)))
        tmp.replace(receipt)
    return changed or bool(pending)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--loop-only", action="store_true")
    args = parser.parse_args()
    root = args.directory
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print("changed" if stage(root, args.loop_only) else "verified")
