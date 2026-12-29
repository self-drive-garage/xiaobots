"""Verify the pinned benchmark release and export only train and validation chats."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import data

DIGEST = "bbc681007708d3a1219e0f3e623c1180cd467855d7465a91fd5c8f5dc3e56b89"


def load_verified(folder):
    """Return all three checked splits with metadata for local evaluation."""
    if data.digest(folder) != DIGEST:
        raise data.DataError("The dataset differs from the pinned sft-data release")
    splits = data.load(folder)
    if data.digest(folder) != DIGEST:
        raise data.DataError("The dataset changed during validation")
    for rows in splits.values():
        for row in rows:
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
    created = []
    try:
        for name, text in files.items():
            path = destination / f"{name}.jsonl"
            with path.open("x", encoding="utf-8") as stream:
                created.append(path)
                stream.write(text)
    except OSError:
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
