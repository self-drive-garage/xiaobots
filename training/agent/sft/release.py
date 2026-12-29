"""Verify the pinned benchmark release and export only train and validation chats."""
import argparse
import hashlib
import json
import os
import posixpath
from pathlib import Path

import data

DIGEST = "6912fc7945b2a33ad5fd2b0c12279f011e92b12352b10921f7903f9b88895530"
PLATFORM_REVISION = "6fd015408f3b09ccc9fde6a033e59269d1371afae70d0240f58e60c65fd1c7b0"


def check_source(ref):
    """Only canonical public PowerRay paths at the reviewed revision qualify."""
    source = ref["source"]
    clean = source.strip().replace("\\", "/")
    for path in (clean, posixpath.normpath(clean)):
        parts = [p.casefold() for p in path.split("/") if p not in ("", ".")]
        if any(pair == ("xiaobots", "platform") for pair in zip(parts, parts[1:])):
            if not (
                source.startswith("xiaobots/platform/powerray/")
                and source == posixpath.normpath(clean)
                and ref["locator"].startswith(PLATFORM_REVISION + ",")
            ):
                raise data.DataError("Unapproved platform source in the release")


def load_verified(folder):
    """Return all three checked splits with metadata for local evaluation."""
    if data.digest(folder) != DIGEST:
        raise data.DataError("The dataset differs from the pinned sft-data release")
    splits = data.load(folder)
    if data.digest(folder) != DIGEST:
        raise data.DataError("The dataset changed during validation")
    for rows in splits.values():
        for row in rows:
            # Removing metadata does not remove design details from answers.
            # Only reviewed platform files at the frozen public revision qualify.
            for ref in row.get("sources", []):
                check_source(ref)
            messages = row["messages"]
            if (row.get("tools") or [m["role"] for m in messages] != ["user", "assistant"]
                    or any(set(m) != {"role", "content"} for m in messages)):
                raise data.DataError("The pinned release requires one plain question and answer per example")
    return splits


def export(folder):
    """Return a content-free summary and two message-only JSONL streams."""
    splits = load_verified(folder)
    summary = {"sha256": DIGEST, "rows": {}, "groups": {}, "staged_sha256": {}}
    files = {}
    for name, rows in splits.items():
        summary["rows"][name] = len(rows)
        summary["groups"][name] = len({data.split_group(row) for row in rows})
        if name in ("train", "validation"):
            text = "".join(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n" for r in rows)
            files[name] = text
            summary["staged_sha256"][name] = hashlib.sha256(text.encode()).hexdigest()
    return summary, files


def write_export(destination, files):
    """Never overwrite an earlier export or leave half of a failed export."""
    if destination.is_symlink():
        raise ValueError("Refusing symlinked export directory")
    created = []
    try:
        for name, text in files.items():
            path = destination / f"{name}.jsonl"
            with path.open("x", encoding="utf-8") as stream:
                created.append(path)
                stream.write(text)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("destination", nargs="?", type=Path, help="existing private export directory")
    args = parser.parse_args()
    try:
        summary, files = export(args.folder)
        if args.destination is not None:
            write_export(args.destination, files)
    except (data.DataError, OSError) as error:
        parser.error(str(error))
    print(json.dumps({"summary": summary}))
