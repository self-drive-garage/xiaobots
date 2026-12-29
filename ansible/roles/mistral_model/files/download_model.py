#!/usr/bin/env python3
"""Provision the native Mistral 5 Flash checkpoint from its pinned public manifest."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.parse
import urllib.request

MANIFEST = Path(__file__).with_name("manifest.json")
INDEX = "consolidated.safetensors.index.json"
SHARDS = {f"consolidated-{i:05d}-of-00013.safetensors" for i in range(1, 14)}
ASSETS = SHARDS | {INDEX, "params.json", "tekken.json", "LICENSE.md", "README.md"}
RECEIPT = ".mistral-complete.json"
BLOCK = 4 * 1024**2


class PublicRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlsplit(newurl)
        host = target.hostname or ""
        if (target.scheme != "https" or target.username is not None or target.port not in (None, 443)
                or not any(host == domain or host.endswith("." + domain)
                           for domain in ("huggingface.co", "hf.co"))):
            raise ValueError("Unexpected download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def digest_for(item):
    if item["algorithm"] == "sha256":
        return hashlib.sha256()
    if item["algorithm"] == "git-blob-sha1":
        # The repository identifies plain Git files by the blob including its header.
        return hashlib.sha1(f"blob {item['size']}\0".encode())
    raise ValueError("Unknown digest algorithm")


def read_digest(path, item):
    digest = digest_for(item)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            digest.update(block)
    return digest


def fingerprint(path):
    stat = path.stat()
    return [stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns]


def resume(part, item, url):
    offset = part.stat().st_size if part.exists() else 0
    size = item["size"]
    if offset > size:
        raise ValueError(f"Oversized partial file for {item['path']}")
    digest = read_digest(part, item) if offset else digest_for(item)
    if offset < size:
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.build_opener(PublicRedirect()).open(request, timeout=120) as response:
            if response.status == 200:
                # The CDN ignored Range. Restart the unpublished file.
                offset, digest = 0, digest_for(item)
            elif (response.status != 206 or
                  response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}"):
                raise ValueError(f"Invalid resume range for {item['path']}")
            with part.open("ab" if offset else "wb") as handle:
                for block in iter(lambda: response.read(BLOCK), b""):
                    offset += len(block)
                    if offset > size:
                        raise ValueError(f"Oversized response for {item['path']}")
                    digest.update(block)
                    handle.write(block)
                handle.flush()
                os.fsync(handle.fileno())
        if offset != size:
            raise OSError("Truncated response")
    if digest.hexdigest() != item["digest"]:
        part.unlink()
        raise OSError("Downloaded checksum mismatch")


def provision(directory, item, base_url):
    name = item["path"]
    final = directory / name
    if final.exists():
        if final.stat().st_size != item["size"] or read_digest(final, item).hexdigest() != item["digest"]:
            raise ValueError(f"Existing {name} failed verification. Move it aside before retrying.")
    else:
        part = directory / ".partial" / name
        for attempt in range(8):
            try:
                resume(part, item, base_url + name)
                break
            except (OSError, http.client.HTTPException) as exc:
                if attempt == 7:
                    # Do not print exceptions containing signed URLs.
                    raise RuntimeError(f"Download failed for {name} ({type(exc).__name__})") from None
                time.sleep(min(2**attempt, 30))
        part.replace(final)
    if (final.stat().st_mode & 0o777) != 0o644:
        final.chmod(0o644)
    return name, fingerprint(final)


def validate_snapshot(directory, manifest):
    index = json.loads((directory / INDEX).read_text())
    if set(index["weight_map"].values()) != SHARDS:
        raise ValueError("Shard index does not match the pinned checkpoint")
    if not 0 < index["metadata"]["total_size"] <= manifest["weight_file_bytes"]:
        raise ValueError("Invalid tensor byte count")


def stage(directory, manifest, check_only=False, reserve=80 * 1024**3):
    items = manifest["files"]
    if len(items) != len(ASSETS) or {item["path"] for item in items} != ASSETS:
        raise ValueError("Expected the 13 native Flash shards, index, Tekken tokenizer, config and notices")
    partial = directory / ".partial"
    receipt = directory / RECEIPT
    for path in directory.iterdir():
        expected = path.is_dir() if path == partial else path.is_file() and path.name in ASSETS | {RECEIPT}
        if path.is_symlink() or not expected:
            raise ValueError(f"Unexpected entry in model directory: {path.name}")
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    cached = {}
    try:
        state = json.loads(receipt.read_text())
        if (isinstance(state, dict) and state.get("manifest_sha256") == key
                and isinstance(state.get("verified"), dict)):
            cached = state["verified"]
    except (FileNotFoundError, ValueError):
        pass  # Never trust a missing or truncated receipt. Recheck all file hashes.
    verified, pending = {}, []
    for item in items:
        name = item["path"]
        path = directory / name
        if path.exists() and cached.get(name) == fingerprint(path):
            verified[name] = cached[name]
        else:
            pending.append(item)
    if not pending:
        validate_snapshot(directory, manifest)
        return False
    if check_only:
        raise ValueError("Missing or changed Mistral Flash files. Reapply the model role.")

    partial.mkdir(mode=0o700, exist_ok=True)
    remaining = 0
    for item in pending:
        part = partial / item["path"]
        if part.is_symlink() or (part.exists() and not part.is_file()):
            raise ValueError(f"Invalid partial file for {part.name}")
        if not (directory / part.name).exists():
            remaining += max(0, item["size"] - (part.stat().st_size if part.exists() else 0))
    if remaining and shutil.disk_usage(directory).free < remaining + reserve:
        raise ValueError(f"Need {remaining + reserve} free bytes including reserve")
    url = f"https://huggingface.co/{manifest['repository']}/resolve/{manifest['revision']}/"
    with ThreadPoolExecutor(max_workers=6) as pool:
        verified.update(pool.map(lambda item: provision(directory, item, url), pending))
    validate_snapshot(directory, manifest)
    temporary = partial / RECEIPT
    if temporary.is_symlink():
        raise ValueError("Invalid receipt location")
    temporary.write_text(json.dumps({"manifest_sha256": key, "verified": verified}))
    temporary.chmod(0o644)
    temporary.replace(receipt)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--repository")
    parser.add_argument("--revision")
    parser.add_argument("--check-only", action="store_true", help="Verify the receipt offline without writing")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    if not args.check_only and (args.repository, args.revision) != (manifest["repository"], manifest["revision"]):
        parser.error("Configured model or revision differs from the pinned manifest")
    fd = os.open(args.model_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        mode = fcntl.LOCK_SH if args.check_only else fcntl.LOCK_EX
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        changed = stage(args.model_dir, manifest, args.check_only)
        print(json.dumps({"changed": changed, "revision": manifest["revision"]}))
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(str(error))
