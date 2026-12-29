#!/usr/bin/env python3
"""Stage a pinned, public model snapshot without an HF SDK or credentials.

LFS files use their content SHA256; ordinary Git files use the Git *blob* SHA1,
including its header. Downloads resume into private partial files. The completion
receipt is published only after all hashes and the safetensors shard index pass.
On subsequent runs a matching receipt plus unchanged file stat data avoids a
multi-terabyte reread; --verify-all deliberately bypasses that local cache.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

REPOSITORY = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
DEFAULT_REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
RECEIPT = ".deepseek-complete.json"
MANIFEST = ".deepseek-download-manifest.json"
CHUNK_BYTES = 4 * 1024 * 1024
REQUIRED_FILES = {
    "config.json", "model.safetensors.index.json", "tokenizer_config.json",
    "tokenizer.json", "chat_template.jinja", "encoding/encoding.py",
}


def checked_url(url: str) -> str:
    """Permit only public HF HTTPS endpoints and HF-controlled download CDNs."""
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    allowed = any(host == base or host.endswith("." + base)
                  for base in ("huggingface.co", "hf.co"))
    if (parsed.scheme != "https" or not allowed or parsed.username
            or parsed.password or parsed.port not in (None, 443)):
        raise ValueError("Refused a download redirect outside public HF HTTPS hosts")
    return url


class PublicHFRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        checked_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_public(url: str, *, headers: dict | None = None):
    # No HF_TOKEN, .netrc, SDK login, or Authorization header is consulted.
    request = urllib.request.Request(checked_url(url), headers=headers or {})
    return urllib.request.build_opener(PublicHFRedirect()).open(request, timeout=120)


def get_metadata(revision: str, repository: str = REPOSITORY) -> dict:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("--revision must be an immutable 40-character commit SHA")
    url = f"https://huggingface.co/api/models/{repository}/revision/{revision}?blobs=true"
    with open_public(url) as response:
        data = json.load(response)
    if data.get("sha") != revision:
        raise ValueError("HF metadata resolved to a different revision")
    return data


def safe_name(name: str) -> str:
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or ".." in path.parts or "\\" in name
            or str(path) != name or any(part.startswith(".") for part in path.parts)):
        raise ValueError("Unsafe snapshot filename")
    return name


def make_manifest(metadata: dict, revision: str, repository: str = REPOSITORY) -> dict:
    if metadata.get("sha") != revision:
        raise ValueError("Metadata revision does not match pin")
    files = []
    seen = set()
    for item in metadata.get("siblings", []):
        name = item.get("rfilename", "")
        # Include the reference encoder used for supervised token masking.
        if ("/" in name and name != "encoding/encoding.py") or name.startswith("."):
            continue
        if not (name.endswith((".safetensors", ".json", ".py", ".model", ".tiktoken", ".jinja", ".txt"))
                or name in ("LICENSE", "README.md")):
            continue
        safe_name(name)
        if name in seen:
            raise ValueError("Duplicate snapshot filename")
        seen.add(name)
        size = item.get("size")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError(f"Missing or invalid size: {name}")
        lfs = item.get("lfs")
        if lfs is not None:
            digest = lfs.get("sha256", "")
            if lfs.get("size") != size or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"Invalid LFS identity: {name}")
            algorithm = "sha256"
        else:
            digest = item.get("blobId", "")
            if not re.fullmatch(r"[0-9a-f]{40}", digest):
                raise ValueError(f"Invalid Git blob identity: {name}")
            algorithm = "git-blob-sha1"
        files.append({"path": name, "size": size, "algorithm": algorithm, "digest": digest})
    required = REQUIRED_FILES
    if not required <= seen:
        raise ValueError("Snapshot is missing required tokenizer, code, or model metadata")
    weights = [f for f in files if f["path"].endswith(".safetensors")]
    if len(weights) != 48:
        raise ValueError("Expected the 48 published shards")
    return {"schema_version": 1, "repository": repository, "revision": revision,
            "files": sorted(files, key=lambda item: item["path"]),
            "total_bytes": sum(item["size"] for item in files),
            "weight_file_bytes": sum(item["size"] for item in weights)}


def manifest_digest(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def model_path(directory: Path, name: str) -> Path:
    path = directory / safe_name(name)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Refused symlink in model snapshot: {name}")
    if path.exists() and not path.is_file():
        raise ValueError(f"Expected ordinary file: {name}")
    return path


def partial_path(directory: Path, revision: str, name: str) -> Path:
    parent = directory / ".deepseek-partial"
    if parent.is_symlink():
        raise ValueError("Refused symlink for partial download directory")
    parent = parent / revision
    if parent.is_symlink():
        raise ValueError("Refused symlink for partial revision directory")
    return model_path(parent, safe_name(name) + ".part")


def new_hasher(item: dict):
    if item["algorithm"] == "sha256":
        return hashlib.sha256()
    if item["algorithm"] != "git-blob-sha1":
        raise ValueError("Unknown file hash algorithm")
    digest = hashlib.sha1()
    digest.update(f"blob {item['size']}\0".encode())
    return digest


def hash_file(path: Path, item: dict) -> str:
    digest = new_hasher(item)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path, item: dict) -> dict:
    stat = path.stat()
    return {**item, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns,
            "inode": stat.st_ino}


def unchanged_verified_files(directory: Path, manifest: dict) -> dict:
    receipt = directory / RECEIPT
    if receipt.is_symlink():
        raise ValueError("Refused symlink completion receipt")
    try:
        data = json.loads(receipt.read_text())
    except (OSError, ValueError):
        return {}
    if (data.get("manifest_sha256") != manifest_digest(manifest)
            or data.get("revision") != manifest["revision"] or data.get("complete") is not True):
        return {}
    records = data.get("files")
    if not isinstance(records, list):
        return {}
    recorded = {record.get("path"): record for record in records if isinstance(record, dict)}
    good = {}
    for item in manifest["files"]:
        path = model_path(directory, item["path"])
        if path.is_file() and path.stat().st_size == item["size"]:
            current = file_record(path, item)
            if recorded.get(item["path"]) == current:
                good[item["path"]] = current
    return good


def preflight(directory: Path, manifest: dict, reserve_bytes: int) -> dict:
    if reserve_bytes < 0:
        raise ValueError("Disk reserve must not be negative")
    existing = directory
    while not existing.exists():
        existing = existing.parent
    free = shutil.disk_usage(existing).free
    remaining = 0
    for item in manifest["files"]:
        path = model_path(directory, item["path"])
        if path.is_file() and path.stat().st_size == item["size"]:
            continue
        part = partial_path(directory, manifest["revision"], item["path"])
        partial_size = part.stat().st_size if part.is_file() else 0
        remaining += item["size"] - min(partial_size, item["size"])
    if remaining + reserve_bytes > free:
        raise ValueError(f"Insufficient disk: need {remaining + reserve_bytes} bytes including reserve; {free} free")
    return {"remaining_download_bytes": remaining, "free_bytes": free,
            "reserve_bytes": reserve_bytes}


def atomic_json(path: Path, data: dict) -> None:
    if path.is_symlink():
        raise ValueError("Refused symlink state file")
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
        parent_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def download_file(directory: Path, revision: str, item: dict, *, attempts: int = 8,
                  repository: str = REPOSITORY) -> dict:
    final = model_path(directory, item["path"])
    if final.exists():
        if final.stat().st_size != item["size"] or hash_file(final, item) != item["digest"]:
            raise ValueError(f"Existing file failed integrity verification: {item['path']}; refusing to overwrite")
        return file_record(final, item)
    part = partial_path(directory, revision, item["path"])
    final.parent.mkdir(parents=True, exist_ok=True)
    part.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repository}/resolve/{revision}/{urllib.parse.quote(item['path'])}"
    for attempt in range(attempts):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset > item["size"]:
                raise ValueError(f"Oversized partial file: {item['path']}")
            digest = new_hasher(item)
            if offset:
                with part.open("rb") as handle:
                    for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
                        digest.update(block)
            if offset < item["size"]:
                headers = {"Accept-Encoding": "identity"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                with open_public(url, headers=headers) as response:
                    status = response.getcode()
                    if status == 206:
                        value = response.headers.get("Content-Range", "")
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value)
                        if (not match or int(match[1]) != offset
                                or int(match[2]) != item["size"] - 1 or int(match[3]) != item["size"]):
                            raise ValueError(f"Invalid resume range: {item['path']}")
                    elif status == 200:
                        # Some CDNs ignore Range. Restart this private partial;
                        # never append the entire object to its existing prefix.
                        offset = 0
                        digest = new_hasher(item)
                    else:
                        raise ValueError(f"Unexpected HTTP status {status}: {item['path']}")
                    with part.open("ab" if offset else "wb") as handle:
                        written = offset
                        while True:
                            block = response.read(CHUNK_BYTES)
                            if not block:
                                break
                            if written + len(block) > item["size"]:
                                raise ValueError(f"Download exceeded expected size: {item['path']}")
                            handle.write(block)
                            digest.update(block)
                            written += len(block)
                        handle.flush()
                        os.fsync(handle.fileno())
                    if written != item["size"]:
                        raise OSError("Incomplete HTTP body")
            if digest.hexdigest() != item["digest"]:
                # Only our unpublished partial is discarded. A final artifact
                # is never replaced after a failed integrity check.
                part.unlink()
                raise OSError("Downloaded checksum mismatch")
            os.replace(part, final)
            return file_record(final, item)
        except (OSError, urllib.error.URLError) as error:
            if attempt + 1 == attempts:
                # Exception text can contain signed CDN URLs. Do not log it.
                raise RuntimeError(f"Download failed after {attempts} attempts: {item['path']} ({type(error).__name__})") from None
            time.sleep(min(2 ** attempt, 30))
    raise AssertionError("Unreachable")


def validate_index(directory: Path, manifest: dict) -> None:
    with model_path(directory, "model.safetensors.index.json").open() as handle:
        index = json.load(handle)
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Empty or invalid safetensors index")
    shards = {safe_name(value) for value in mapping.values()}
    downloaded = {item["path"] for item in manifest["files"] if item["path"].endswith(".safetensors")}
    if shards != downloaded:
        raise ValueError("Safetensors index does not match the complete downloaded shard set")
    tensor_bytes = index.get("metadata", {}).get("total_size")
    if isinstance(tensor_bytes, float) and tensor_bytes.is_integer():
        tensor_bytes = int(tensor_bytes)
    if (not isinstance(tensor_bytes, int) or isinstance(tensor_bytes, bool)
            or not 0 < tensor_bytes <= manifest["weight_file_bytes"]):
        raise ValueError("Invalid safetensors total tensor size")


def load_manifest(path: Path | None = None) -> dict:
    return json.loads((path or Path(__file__).with_name("manifest.json")).read_text())


def run(args: argparse.Namespace) -> dict:
    directory = Path(args.model_dir).expanduser().absolute()
    if directory.is_symlink():
        raise ValueError("Model directory must not be a symlink")
    repository = getattr(args, "repository", REPOSITORY)
    manifest = load_manifest(getattr(args, "manifest", None))
    if manifest["revision"] != args.revision or manifest["repository"] != repository:
        raise ValueError("The pinned manifest does not match the requested checkpoint")
    space = preflight(directory, manifest, int(args.reserve_gib * 2 ** 30))
    summary = {"repository": repository, "revision": args.revision,
               "manifest_sha256": manifest_digest(manifest), "file_count": len(manifest["files"]),
               "total_bytes": manifest["total_bytes"], "weight_file_bytes": manifest["weight_file_bytes"], **space}
    if args.metadata_only:
        return {**summary, "complete": False, "metadata_only": True}
    if getattr(args, "check_only", False):
        if len(unchanged_verified_files(directory, manifest)) != len(manifest["files"]):
            raise ValueError("Missing or modified model files. Reapply model.yml")
        validate_index(directory, manifest)
        return {**summary, "complete": True, "changed": False}
    directory.mkdir(parents=True, exist_ok=True)
    # Exclusive process lock: two Ansible invocations must not append the same
    # partial files concurrently. flock releases automatically after a crash.
    import fcntl
    lock_path = directory / ".deepseek-download.lock"
    if lock_path.is_symlink():
        raise ValueError("Refused symlink download lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another model downloader holds the snapshot lock") from None
        cached = {} if args.verify_all else unchanged_verified_files(directory, manifest)
        if len(cached) == len(manifest["files"]):
            validate_index(directory, manifest)
            return {**summary, "complete": True, "changed": False, "cached_files": len(cached)}
        atomic_json(directory / MANIFEST, manifest)
        records = list(cached.values())
        pending = [item for item in manifest["files"] if item["path"] not in cached]
        if pending:
            atomic_json(directory / RECEIPT, {"complete": False, "revision": args.revision,
                                           "manifest_sha256": manifest_digest(manifest)})
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(download_file, directory, args.revision, item, repository=repository)
                       for item in pending]
            for future in concurrent.futures.as_completed(futures):
                record = future.result()
                records.append(record)
                print(json.dumps({"verified": record["path"], "bytes": record["size"]}), flush=True)
        validate_index(directory, manifest)
        receipt = {**summary, "complete": True, "verified_at_unix": time.time(),
                   "verification": "content-hashes-and-unchanged-local-receipt",
                   "files": sorted(records, key=lambda item: item["path"])}
        atomic_json(directory / RECEIPT, receipt)
        return {**summary, "complete": True, "changed": True, "cached_files": len(cached), "receipt": str(directory / RECEIPT)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--manifest", type=Path, help="pinned file list; by default DeepSeek's, next to this script")
    parser.add_argument("--repository", default=REPOSITORY)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--reserve-gib", type=float, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--verify-all", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or not 0 <= args.reserve_gib <= 10000:
        parser.error("workers must be 1..16 and reserve-gib must be 0..10000")
    try:
        print(json.dumps(run(args), sort_keys=True), flush=True)
        return 0
    except (ValueError, RuntimeError) as error:
        print(json.dumps({"complete": False, "error": str(error)}), file=sys.stderr)
    except Exception as error:
        print(json.dumps({"complete": False, "error": type(error).__name__}), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
