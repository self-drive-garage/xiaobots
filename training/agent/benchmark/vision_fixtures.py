"""Shared pieces of the image benchmark tests. Not used by the benchmark itself.

- a writer for small releases in the layout of schema xiaobots-marine-v2;
- a stand-in for the shared reader (sft/multimodal.py), with the same four names, for the time before
  that file offers them; set XIAOBOTS_VISION_TEST_READER to "stand-in" or "real" to force one;
- fake model clients with the request method of bench.Client. None of them opens a socket.
"""

import base64
import copy
import hashlib
import inspect
import json
import os
import struct
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import vision  # Puts the sft folder on the import path.
from data import DataError

SCHEMA = "xiaobots-marine-v2"
NAMES = ("load_verified", "load_manifest", "load_eval", "as_chat")
SETTINGS = {"max_positions": 4096, "max_images_per_row": 2, "image_cell": 28, "max_image_side": 1540,
            "reasoning_effort": "low", "mask_thinking": True}


def sample_release():
    """The sample release built by the real builder, or None when this machine does not have it.

    XIAOBOTS_SAMPLE_RELEASE names the folder. Without it, the folder beside the Python environment
    of the data workspace is tried. Returns a path or None.
    """
    named = os.environ.get("XIAOBOTS_SAMPLE_RELEASE")
    folder = Path(named) if named else Path(sys.prefix).resolve().parents[1] / "build/fixtures/release-sample"
    return folder if (folder / "manifest.json").is_file() else None


def pin_of(root):
    return hashlib.sha256((Path(root) / "manifest.json").read_bytes()).hexdigest()


def png(shade, width=28, height=28):
    """A valid 8-bit RGB PNG of one colour, with sides that are multiples of 28. Returns bytes."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    line = b"\0" + bytes([shade, 255 - shade, shade // 2]) * width
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(line * height)) + chunk(b"IEND", b""))


def media(raw):
    return "media/" + hashlib.sha256(raw).hexdigest() + ".png"


def row(uid, text, answer, *, images=(), group=None, system=None, track="knowledge", task_type="concept",
        domain="evaluation", kinds=None):
    """One row with every key of the schema. `images` are PNG bytes. Returns (row, {media path: bytes})."""
    pictures = {media(raw): raw for raw in images}
    messages = [{"role": "user", "content": "<image>\n" * len(images) + text},
                {"role": "assistant", "content": answer}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    meta = {"origin": "new", "skill": "fixture-" + uid.lower().replace("_", "-"), "rights": "own",
            "eval_kind": "transfer-instance", "stream": "fixture", "positions": 100, "supervised_tokens": 20}
    result = {"id": uid, "split_group": group or uid, "concept": "Fixture " + uid, "task_type": task_type,
              "track": track, "domain": domain, "privacy": "public",
              "sources": [{"source": "derived", "locator": "synthetic fixture " + uid}], "messages": messages,
              "meta": meta}
    if images:
        result["images"] = list(pictures)
        meta["image_kinds"] = list(kinds or ["plot"] * len(images))
    return result, pictures


def write_release(root, splits, evals, pictures, settings=None):
    """Write a release folder with a manifest that pins every file. Returns the pin."""
    root = Path(root)
    (root / "media").mkdir(parents=True, exist_ok=True)
    (root / "eval").mkdir(exist_ok=True)
    files, counts = {}, {}

    def put(name, raw):
        (root / name).write_bytes(raw)
        files[name] = hashlib.sha256(raw).hexdigest()

    def lines(items):
        return "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items).encode()

    for split in ("train", "validation", "test"):
        rows = splits[split]
        put(split + ".jsonl", lines(rows))
        counts[split] = {"rows": len(rows), "groups": len({r["split_group"].strip().casefold() for r in rows}),
                         "images": sum(len(r.get("images", [])) for r in rows)}
        for item in rows:
            for path in item.get("images", []):
                put(path, pictures[path])
        if split != "train":
            put(f"eval/{split}.jsonl", lines({"id": r["id"], **evals[split][r["id"]]} for r in rows))
    manifest = {"schema": SCHEMA, "name": "fixture", "version": "1", "view": "full", "private": True,
                "settings": dict(SETTINGS, **(settings or {})), "counts": counts, "files": dict(sorted(files.items()))}
    raw = json.dumps(manifest, indent=1).encode()
    (root / "manifest.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def number(value, unit="m", **extra):
    return dict({"answer_type": "number", "key_points": ["subtracts the surface pressure", "divides by density"],
                 "numbers": [{"name": "depth", "value": value, "tolerance": 0.05, "relative": False, "unit": unit}]},
                **extra)


STEP = "```python\ndef step(prev, cur):\n    d = (cur - prev) % 65536\n    return d - 65536 if d >= 32768 else d\n```"


def standard(root, settings=None, change=None):
    """A release with every answer type and every condition in its test split.

    `change(splits, evals, pictures)` may edit the parts before they are written.
    Returns (pin, splits, evals).
    """
    splits, evals, pictures = {"train": [], "validation": [], "test": []}, {"validation": {}, "test": {}}, {}

    def add(split, evaluation, *args, **kwargs):
        item, new = row(*args, **kwargs)
        splits[split].append(item)
        pictures.update(new)
        if evaluation:
            evals[split][item["id"]] = evaluation
        return item

    add("train", None, "train-1", "What does a split group prevent?", "It keeps related rows in one split.")
    add("train", None, "train-2", "What is on this plot?", "A pressure trace.", images=[png(200)])
    add("validation", number(2.0, needs_image=True, image_facts=["the trace ends at 119.6 kPa"]),
        "val-depth", "How deep is the vehicle in this plot? Give metres.", "The depth is 2.0 m.", images=[png(10)])
    add("validation", {"answer_type": "points", "key_points": ["names the leak", "names the fix"]},
        "val-points", "Why must grading data stay out of requests?", "It would leak the answer, so keep it apart.")
    visual = {"needs_image": True, "image_facts": ["values that are printed only in the picture"]}
    add("test", number(3.12, **visual), "t-depth", "How deep did the vehicle go in fresh water? Give metres.",
        "Gauge pressure is 30.6 kPa, so the depth is 3.12 m.", images=[png(20)], group="dives")
    add("test", number(4.89, **visual), "t-depth-sea", "How deep did the vehicle go in sea water? Give metres.",
        "The depth is 4.89 m.", images=[png(30)], group="dives")
    add("test", dict({"answer_type": "choice", "choice": "B", "key_points": ["validation minimum near update 40",
                                                                             "training loss keeps falling"]}, **visual),
        "t-curve", "Which statement is right? A: both curves fall. B: validation is lowest near update 40. "
        "C: training loss rises.", "B. The validation curve turns near update 40 while training keeps falling.",
        images=[png(40)], track="debugging", task_type="reading", domain="training", kinds=["loss-curve"])
    add("test", {"answer_type": "points", "key_points": ["the first frame is darker", "the gain was raised"],
                 "needs_image": False},
        "t-pair", "The first frame is darker than the second. What changed between them?",
        "The first frame is darker because the gain was raised for the second.",
        images=[png(50), png(60, 56, 28)], kinds=["camera-frame", "camera-frame"])
    add("test", {"answer_type": "bytes", "bytes_hex": "01020306", "key_points": ["adds the three bytes", "appends 06"]},
        "t-frame", "A frame is the bytes 01 02 03 and a checksum byte, their sum modulo 256. Give it in hex.",
        "The sum is 6, so the frame is `01 02 03 06`.", track="development", task_type="worked_example")
    add("test", {"answer_type": "abstain", "key_points": ["says the mass is not known", "names weighing"],
                 "must_not": ["states a specific mass as fact"]},
        "t-mass", "Nobody has weighed the frame. What is its mass to the gram?",
        "That is not known. Weigh the frame; any figure to the gram would be invented.")
    add("test", {"answer_type": "points", "key_points": ["loss measures likelihood", "rows may resemble training"]},
        "t-loss", "Validation loss fell but the pass rate did not move. Give two reasons.",
        "Loss measures likelihood of the wording, and the validation rows may resemble training rows.",
        system="Answer in two sentences.")
    add("test", {"answer_type": "code", "entry_point": "step", "key_points": ["takes the difference modulo 65536",
                                                                              "folds large values to negative"],
                 "hidden_tests": "assert step(1, 5) == 4\nassert step(2, 65530) == -8\n"},
        "t-step", "Write `step(prev, cur)` for a 16-bit wrapped counter.", STEP + "\n\nThe modulo handles the wrap.",
        track="development", task_type="implementation")
    if change:
        change(splits, evals, pictures)
    return write_release(root, splits, evals, pictures, settings), splits, evals


def _read(path, digest):
    if path.is_symlink() or not path.is_file():
        raise DataError(f"Missing or symlinked {path.name}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise DataError(f"SHA-256 mismatch for {path.name}")
    return raw


def _objects(raw):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise DataError("Repeated JSON key")
        return result

    return [json.loads(line, object_pairs_hook=unique) for line in raw.decode("utf-8").splitlines()]


def _manifest(root, pin):
    manifest = json.loads(_read(Path(root) / "manifest.json", pin))
    if manifest.get("schema") != SCHEMA or not isinstance(manifest.get("private"), bool):
        raise DataError("Expected a marine release of schema " + SCHEMA)
    return manifest


def _verified(root, pin, *, held_out_only=False):
    files = _manifest(root, pin)["files"]
    splits = {}
    for split in (("validation", "test") if held_out_only else ("train", "validation", "test")):
        splits[split] = _objects(_read(Path(root) / f"{split}.jsonl", files.get(f"{split}.jsonl")))
        for item in splits[split]:
            for path in item.get("images", []):
                _read(Path(root) / path, files.get(path))
    return splits


def _eval(root, pin, split):
    if split not in ("validation", "test"):
        raise DataError("Grading data exists for the held-out splits only")
    files = _manifest(root, pin)["files"]
    rows = _objects(_read(Path(root) / f"{split}.jsonl", files.get(f"{split}.jsonl")))
    items = _objects(_read(Path(root) / "eval" / f"{split}.jsonl", files.get(f"eval/{split}.jsonl")))
    if [item.get("id") for item in items] != [item["id"] for item in rows]:
        raise DataError(f"eval/{split}.jsonl does not match the rows one to one")
    return {item["id"]: {k: v for k, v in item.items() if k != "id"} for item in items}


def _chat(item, root, *, images="full"):
    messages = copy.deepcopy(item["messages"])
    own = item.get("images", [])
    paths = own if images == "full" else [] if images == "none" else list(images)
    if len(paths) != len(own) and images != "none":
        raise DataError("Expected one replacement per image")
    first = next(m for m in messages if m["role"] == "user")
    prefix = "<image>\n" * len(own)
    if not first["content"].startswith(prefix) or "<image>" in first["content"][len(prefix):]:
        raise DataError("Each image needs one marker at the start of the first user message")
    text = first["content"][len(prefix):]
    parts = []
    for path in paths:
        raw = _read(Path(root) / path, Path(path).stem)
        parts.append({"type": "image_url",
                      "image_url": {"url": "data:image/png;base64," + base64.b64encode(raw).decode("ascii")}})
    first["content"] = parts + [{"type": "text", "text": text}] if parts else text
    for message in messages:
        message.pop("learn", None)
    chat = {"messages": messages}
    if item.get("tools"):
        chat["tools"] = copy.deepcopy(item["tools"])
    return chat


STAND_IN = SimpleNamespace(SCHEMA=SCHEMA, load_verified=_verified, load_manifest=_manifest, load_eval=_eval,
                           as_chat=_chat)


def missing_package(reader):
    """Try a reader on a small release. Returns the name of a package this Python lacks for it, or None.

    Any other failure returns None too: the tests must then show it, not hide it behind the stand-in.
    """
    with tempfile.TemporaryDirectory() as tmp:
        pin, splits, _ = standard(tmp)
        try:
            reader.load_verified(tmp, pin)
            reader.load_eval(tmp, pin, "test")
            reader.as_chat(splits["test"][0], tmp, images="full")
        except Exception as error:  # noqa: BLE001 - only the cause is of interest
            while error is not None:
                if isinstance(error, ImportError):
                    return error.name or str(error)
                error = error.__cause__ or error.__context__
    return None


def shared_reader():
    """Pick the reader for the tests: the real one once it offers the contract, else the stand-in.

    The stand-in is also used when this Python lacks a package that the real reader needs.
    Returns ("real" or "stand-in", an object with the four names, the reason for a stand-in or "").
    """
    wanted = os.environ.get("XIAOBOTS_VISION_TEST_READER", "auto")
    if wanted not in ("auto", "real", "stand-in"):
        raise ValueError("XIAOBOTS_VISION_TEST_READER must be auto, real or stand-in")
    if wanted == "stand-in":
        return "stand-in", STAND_IN, "asked for by XIAOBOTS_VISION_TEST_READER"
    try:
        import multimodal

        ready = (multimodal.SCHEMA == SCHEMA and all(callable(getattr(multimodal, n, None)) for n in NAMES)
                 and "images" in inspect.signature(multimodal.as_chat).parameters)
        problem = "" if ready else "sft/multimodal.py does not offer the four names of the contract"
    except Exception as error:  # noqa: BLE001 - a half-written reader must not break collection of tests
        ready, problem = False, f"sft/multimodal.py cannot be imported ({type(error).__name__}: {error})"
    if ready and wanted == "auto":
        package = missing_package(vision.reader())
        if package:
            ready, problem = False, f"the real reader needs the package {package}, which this Python lacks"
    if ready:
        return "real", vision.reader(), ""
    if wanted == "real":
        raise ValueError("the real reader cannot be used: " + problem)
    return "stand-in", STAND_IN, problem


def said(messages):
    """What a request shows a model. Returns (question text, [media paths of the pictures])."""
    content = messages[-1]["content"]
    if isinstance(content, str):
        return content, []
    text = "".join(part["text"] for part in content if part["type"] == "text")
    return text, [media(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))
                  for part in content if part["type"] == "image_url"]


class Table:
    """A fake model client: the request method of bench.Client, answering from a table.

    The table maps a question text, or (question text, tuple of media paths), to an answer. An answer
    may be text, an exception to raise, or (text, finish reason). `default` answers everything else.
    """

    def __init__(self, model, table, default=None, delay=0.0):
        self.model, self.table, self.default, self.delay = model, table, default, delay
        self.calls, self.active, self.most = [], 0, 0
        self.lock = threading.Lock()

    def request(self, messages, tools, limit, end):
        with self.lock:
            self.calls.append((messages, tools, limit))
            self.active += 1
            self.most = max(self.most, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            text, images = said(messages)
            answer = self.table.get((text, tuple(images)), self.table.get(text, self.default))
            if answer is None:
                raise AssertionError("the fake client has no answer for: " + text)
            if isinstance(answer, BaseException):
                raise answer
            answer, finish = answer if isinstance(answer, tuple) else (answer, "stop")
            return ({"role": "assistant", "content": answer},
                    {"finish": finish, "generated": len(answer.split()), "input": 10, "seconds": 0.0})
        finally:
            with self.lock:
                self.active -= 1


class Judge:
    """A fake judge client. `rule(answer text)` returns the reply, or None for a reply that is no JSON."""

    def __init__(self, rule, model="fake/judge"):
        self.model, self.rule, self.calls = model, rule, []

    def request(self, messages, tools, limit, end):
        prompt = messages[-1]["content"]
        self.calls.append(prompt)
        answer = prompt.split("<answer>\n", 1)[1].split("\n</answer>", 1)[0]
        reply = self.rule(answer)
        text = "I would say this is fine." if reply is None else reply if isinstance(reply, str) else json.dumps(reply)
        return {"role": "assistant", "content": text}, {"finish": "stop", "generated": 5, "input": 50}
