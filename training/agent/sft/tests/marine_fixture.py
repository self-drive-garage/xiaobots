"""Small releases of schema xiaobots-marine-v2, written to a temporary folder for the tests.

XIAOBOTS_SAMPLE_RELEASE names the folder of the sample release built with the real builder and FLASH_TEKKEN the
Flash tokenizer file. Tests that need one of them are skipped when it is not set.
"""

import copy
import hashlib
import io
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import multimodal as mm

SAMPLE = os.getenv("XIAOBOTS_SAMPLE_RELEASE")
TEKKEN = os.getenv("FLASH_TEKKEN")
SETTINGS = {"max_positions": 4096, "max_images_per_row": 2, "image_cell": 28, "max_image_side": 1540,
            "reasoning_effort": "low", "mask_thinking": True}
TOOL = {"type": "function", "function": {
    "name": "read_register", "description": "Read one register.", "parameters": {
        "type": "object", "properties": {"address": {"type": "integer"}}, "required": ["address"]}}}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def png(size=(56, 28), colour="red", mode="RGB", **save):
    """PNG bytes of one flat image. The default is a conforming 8-bit RGB picture of two cells."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.new(mode, size, colour).save(buffer, format="PNG", **save)
    return buffer.getvalue()


def row(uid, question, answer="Answer.", **changes):
    return dict({"id": uid, "split_group": uid, "concept": "Inspection", "task_type": "design",
                 "track": "debugging", "domain": "hardware", "privacy": "public",
                 "sources": [{"source": "derived", "locator": uid}],
                 "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
                 "meta": {"origin": "new", "skill": "test", "rights": "own"}}, **changes)


def call(uid, address):
    return {"role": "assistant", "content": "", "tool_calls": [{
        "id": uid, "type": "function", "function": {"name": "read_register",
                                                    "arguments": json.dumps({"address": address})}}]}


def sample_pin():
    return sha((Path(SAMPLE) / "manifest.json").read_bytes())


class Release:
    """Rows, grading data and images of a release. pin() writes it and returns the manifest's SHA-256."""

    def __init__(self, root):
        self.root = Path(root)
        self.splits = {"train": [row("train-1", "What holds the frame together?"),
                                 row("train-2", "Which register names the sensor?", track="knowledge")],
                       "validation": [row("validation-1", "How is the hull sealed?", track="development")],
                       "test": [row("test-1", "Why is the tether a test aid only?", track="knowledge")]}
        self.evals = {split: {r["id"]: {"id": r["id"], "answer_type": "points",
                                        "key_points": ["names the part", "gives the reason"]}
                              for r in self.splits[split]} for split in mm.HELD_OUT}
        self.manifest = {"schema": mm.SCHEMA, "name": "synthetic", "version": "1", "view": "full",
                         "private": True, "settings": dict(SETTINGS)}
        self.extra = {}  # further entries for the manifest's file list

    def image(self, raw=None, **options):
        """Store an image under its hash and return its media path."""
        raw = png(**options) if raw is None else raw
        path = f"media/{sha(raw)}.png"
        (self.root / "media").mkdir(exist_ok=True)
        (self.root / path).write_bytes(raw)
        return path

    def show(self, target, *paths):
        """Attach images to a row and put their markers in front of its first question."""
        first = next(m for m in target["messages"] if m["role"] == "user")
        first["content"] = "<image>\n" * len(paths) + first["content"]
        target["images"] = list(paths)

    def pin(self, **changes):
        files, counts = dict(self.extra), {}
        for split, rows in self.splits.items():
            raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
            (self.root / f"{split}.jsonl").write_bytes(raw)
            files[f"{split}.jsonl"] = sha(raw)
            images = [path for r in rows for path in r.get("images", []) if isinstance(r.get("images"), list)]
            files.update({path: Path(path).stem for path in images
                          if isinstance(path, str) and mm.MEDIA.fullmatch(path)})
            groups = {r["split_group"].strip().casefold() for r in rows if isinstance(r.get("split_group"), str)}
            counts[split] = {"rows": len(rows), "groups": len(groups), "images": len(images)}
        (self.root / "eval").mkdir(exist_ok=True)
        for split, items in self.evals.items():
            raw = "".join(json.dumps(item) + "\n" for item in items.values()).encode()
            (self.root / f"eval/{split}.jsonl").write_bytes(raw)
            files[f"eval/{split}.jsonl"] = sha(raw)
        manifest = copy.deepcopy(dict(self.manifest, counts=counts, files=dict(sorted(files.items()))))
        for key, value in changes.items():
            target = manifest
            *parents, last = key.split("__")
            for parent in parents:
                target = target[parent]
            if value is None:
                target.pop(last)
            else:
                target[last] = value
        raw = (json.dumps(manifest, indent=1) + "\n").encode()
        (self.root / "manifest.json").write_bytes(raw)
        return sha(raw)
