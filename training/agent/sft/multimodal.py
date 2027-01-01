"""Pinned marine release (schema xiaobots-marine-v2): shared reader, checker, Flash encoding, batches and loss.

  multimodal.py check ROOT SHA256 [--tekken FILE] [--check-batches]
                      [--write-digests FILE] [--digests FILE] [--expect-digest SPLIT=HEX ...]
  multimodal.py preflight --config multimodal.yaml [--root DIR] [--sha256 PIN] [--tekken FILE] [--digests FILE]

Nothing here downloads a model, opens a network connection, exports data or trains. The benchmark imports
SCHEMA, load_verified, load_manifest, load_eval and as_chat from this file. See MULTIMODAL.md.
"""

import argparse
import base64
import copy
import hashlib
import io
import json
import random
import re
import struct
import sys
import warnings
import zlib
from pathlib import Path

if __package__:
    from . import data
else:
    import data


SCHEMA = "xiaobots-marine-v2"
MEDIA = re.compile(r"media/([0-9a-f]{64})\.png")
SHA256 = re.compile(r"[0-9a-f]{64}")
TEKKEN_SHA256 = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
# The pair locked by the pinned trainer. Other versions only warn: the encoding digest decides.
REFERENCE_VERSIONS = {"mistral-common": "1.13.0", "tiktoken": "0.12.0"}
TASK_TYPES = ("concept", "derivation", "worked_example", "implementation", "design", "debugging", "reading")
TRACKS = ("knowledge", "development", "debugging")
HELD_OUT = ("validation", "test")
ANSWER_TYPES = ("number", "choice", "points", "code", "bytes", "abstain")
MANIFEST_KEYS = {"schema", "name", "version", "view", "private", "settings", "counts", "files"}
SETTINGS = {"max_positions", "max_images_per_row", "image_cell", "max_image_side", "reasoning_effort",
            "mask_thinking"}
ROW_KEYS = {"id", "split_group", "concept", "task_type", "track", "domain", "privacy", "sources", "messages",
            "tools", "images", "meta"}
MESSAGE_KEYS = {"system": {"role", "content"}, "user": {"role", "content"},
                "assistant": {"role", "content", "tool_calls", "learn"},
                "tool": {"role", "content", "tool_call_id"}}
EVAL_KEYS = {"id", "answer_type", "numbers", "choice", "key_points", "must_not", "hidden_tests", "entry_point",
             "bytes_hex", "needs_image", "image_facts"}
# What each answer type cannot be graded without.
EVAL_NEEDS = {"number": ("numbers",), "choice": ("choice",), "points": (), "code": ("hidden_tests", "entry_point"),
              "bytes": ("bytes_hex",), "abstain": ("must_not",)}
MARKER = "<image>"
ONLY_FIRST = 'the marker "<image>" may only stand at the start of the first user message'
TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
# Fixed by the Flash checkpoint: one image token covers 28 x 28 pixels and no side exceeds 1,540 pixels.
CELL, MAX_SIDE = 28, 1540
# First column, first row, column step and row step of the seven passes of an interlaced PNG.
ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))
IGNORE = -100
PAD = 11  # <pad> in the pinned tekken.json


# ---------------------------------------------------------------------------------------------------------
# Shared reader and checker
# ---------------------------------------------------------------------------------------------------------

def _read(path, digest):
    data.need(not path.is_symlink() and path.is_file(), f"Missing or symlinked {path.name}")
    raw = path.read_bytes()
    data.need(hashlib.sha256(raw).hexdigest() == digest, f"SHA-256 mismatch for {path.name}")
    return raw


def _object(pairs):
    result = dict(pairs)
    data.need(len(result) == len(pairs), "repeated JSON key")
    return result


def _check_nesting(value):
    # Some JSON decoders accept nesting that the recursive schema and chat consumers cannot handle.
    if isinstance(value, (dict, list)):
        for child in value.values() if isinstance(value, dict) else value:
            _check_nesting(child)


def _json(raw):
    """Parse one JSON object. Repeated keys, NaN, infinity, overflowing exponents and text that cannot be
    stored as UTF-8 (half of a surrogate pair) are errors."""
    try:
        result = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw, object_pairs_hook=_object)
        _check_nesting(result)
        json.dumps(result, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except data.DataError:
        raise
    except UnicodeEncodeError:
        raise data.DataError("text with half of a surrogate pair is not valid Unicode") from None
    except (ValueError, RecursionError):
        raise data.DataError("not valid JSON") from None
    data.need(isinstance(result, dict), "expected a JSON object")
    return result


def _located(where, error):
    """One line with the file and line for anything that goes wrong while reading a line."""
    reason = " ".join(str(error).split()) or type(error).__name__
    if not isinstance(error, data.DataError):
        reason = f"malformed input ({type(error).__name__}: {reason})"
    return data.DataError(f"{where}: {reason}")


def _lines(name, raw):
    for number, line in enumerate(io.BytesIO(raw), 1):
        yield f"{name} line {number}", line


def _image_bytes(root, name):
    match = MEDIA.fullmatch(name) if isinstance(name, str) else None
    data.need(match and not (root / "media").is_symlink(), "Invalid or symlinked media path")
    return _read(root / name, match[1])


def _png_size(raw):
    """Width and height from the PNG header."""
    data.need(raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR" and len(raw) > 32, "not a PNG file")
    return struct.unpack(">II", raw[16:24])


def _png_complete(raw, width, height):
    """True when an 8-bit RGB PNG holds image data for every row. The decoder shows missing rows as black."""
    passes = ADAM7 if raw[28] else ((0, 0, 1, 1),)
    sizes = [(-(-(width - x) // dx), -(-(height - y) // dy)) for x, y, dx, dy in passes]
    needed = sum(rows * (1 + 3 * columns) for columns, rows in sizes if columns > 0 and rows > 0)
    packed, offset = [], 8
    while offset + 8 <= len(raw):
        size, kind = struct.unpack(">I4s", raw[offset:offset + 8])
        if kind == b"IDAT":
            packed.append(raw[offset + 8:offset + 8 + size])
        offset += size + 12
    return len(zlib.decompressobj().decompress(b"".join(packed), needed)) == needed


def _check_png(raw, settings):
    """Accept only what never needs a resize or a conversion. Returns a hash of the decoded pixels."""
    from PIL import Image

    width, height = _png_size(raw)
    depth, colour = raw[24], raw[25]
    cell, side = settings["image_cell"], settings["max_image_side"]
    data.need(depth == 8 and colour == 2, "image must be 8-bit RGB without palette, alpha or grey levels")
    data.need(0 < width <= side and 0 < height <= side and width % cell == height % cell == 0,
              f"image is {width} x {height}; both sides must be multiples of {cell} and at most {side}")
    try:
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as img:
            plain = img.n_frames == 1 and img.mode == "RGB" and "transparency" not in img.info
            img.verify()
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as img:
            pixels = img.tobytes()
            plain = plain and img.size == (width, height) and len(pixels) == 3 * width * height
        complete = _png_complete(raw, width, height)
    except Exception as error:  # Pillow raises SyntaxError, OSError, ValueError and its own classes.
        raise data.DataError(f"broken PNG ({type(error).__name__})") from None
    data.need(plain, "image must be one still 8-bit RGB frame without transparency")
    data.need(complete, "the PNG holds image data for fewer rows than its height")
    return hashlib.sha256(struct.pack(">II", width, height) + pixels).hexdigest()


def image_tokens(width, height, cell=CELL):
    """Positions one stored image costs: a row of cells plus one break or end token per row of cells."""
    return (height // cell) * (width // cell + 1)


def _question(messages, count):
    """Return the first user message and its text without the leading image markers."""
    first = next((m for m in messages if m["role"] == "user"), None)
    data.need(first is not None, "no user message")
    prefix = (MARKER + "\n") * count
    for message in messages:
        text = message.get("content") or ""
        if message is first:
            data.need(text.count(MARKER) == count and text.startswith(prefix),
                      'the first user message must start with one "<image>\\n" per image and hold no other marker')
            data.need(text[len(prefix):].strip(), "the first user message has no text after the image markers")
        else:
            data.need(MARKER not in text, ONLY_FIRST)
    return first, first["content"][len(prefix):]


def _check_secrets(record):
    plain = json.dumps(record, ensure_ascii=False).replace('\\"', '"')
    for kind, pattern in data.SECRETS.items():
        data.need(not re.search(pattern, plain), f"looks like it contains {kind}")


def _check_row(row, split, settings):
    """Check one row. Returns its first user message and that message's text without markers."""
    need = data.need
    need(isinstance(row, dict), "each line must be a JSON object")
    unknown, missing = set(row) - ROW_KEYS, ROW_KEYS - {"tools", "images"} - set(row)
    need(not unknown, f"unknown keys {sorted(unknown)}")
    need(not missing, f"missing keys {sorted(missing)}")
    for key in ("id", "split_group", "concept", "domain"):
        data.text(row[key], key)
    need(row["task_type"] in TASK_TYPES, f"task_type must be one of {list(TASK_TYPES)}")
    need(row["track"] in TRACKS, f"track must be one of {list(TRACKS)}")
    need(row["privacy"] in ("public", "private"), 'privacy must be "public" or "private"')
    need(isinstance(row["meta"], dict), "meta must be an object")
    _check_secrets(row)
    # Rules that are narrower here than in the text release come first, so that their message is the one shown.
    for number, message in enumerate(row["messages"] if isinstance(row["messages"], list) else [], 1):
        if isinstance(message, dict) and isinstance(message.get("role"), str) and message["role"] in MESSAGE_KEYS:
            extra = set(message) - MESSAGE_KEYS[message["role"]]
            need(not extra, f"message {number}: unknown keys {sorted(extra)}")
            need("tool_calls" not in message or (isinstance(message["tool_calls"], list) and message["tool_calls"]),
                 f"message {number}: tool_calls must be a non-empty list")
    # The text validator checks sources, tool schemas, call arguments and the order of turns.
    # Its five task types are the text release's; the seven of this schema were checked above.
    chat = {key: row[key] for key in ("concept", "split_group", "sources", "messages", "tools") if key in row}
    data.check_example(dict(chat, task_type="concept"))
    for tool in row.get("tools", []):
        fn = tool["function"]
        need(set(tool) <= {"type", "function"} and set(fn) <= {"name", "description", "parameters", "strict"}
             and isinstance(fn.get("description", ""), str) and isinstance(fn.get("strict", False), bool),
             "unexpected fields in a tool definition")
        # The Flash tokenizer refuses any other name, in a definition and in a call.
        need(TOOL_NAME.fullmatch(fn["name"]),
             f"tool name {fn['name']!r} must be 1 to 64 letters, digits, underscores or dashes")
        need(MARKER not in json.dumps(tool, ensure_ascii=False), f"a tool definition holds the marker; {ONLY_FIRST}")
    calls = set()
    for number, message in enumerate(row["messages"], 1):
        where = f"message {number}"
        text = message.get("content") or ""
        need(message["role"] != "assistant" or text == text.strip(),
             f"{where}: assistant text has leading or trailing white space")
        for call in message.get("tool_calls", []):
            need(set(call) <= {"type", "id", "function"} and set(call["function"]) == {"name", "arguments"},
                 f"{where}: unexpected fields in a tool call")
            need(call["id"] != "null" and call["id"] not in calls, f"{where}: invalid or repeated tool call id")
            calls.add(call["id"])
            need(isinstance(call["function"]["arguments"], str), f"{where}: tool arguments must be a JSON string")
            # The model reads the arguments as they are written again from their parsed value.
            need(MARKER not in json.dumps(_json(call["function"]["arguments"]), ensure_ascii=False),
                 f"{where}: tool arguments hold the marker; {ONLY_FIRST}")
    if split in HELD_OUT:
        roles = [m["role"] for m in row["messages"]]
        need(roles in (["user", "assistant"], ["system", "user", "assistant"]) and not row.get("tools"),
             "a held-out row has one user turn, one assistant turn, an optional system message and no tools")
    images = row.get("images", [])
    need(isinstance(images, list) and (images or "images" not in row), "images, when present, must be a non-empty list")
    need(all(isinstance(path, str) and MEDIA.fullmatch(path) for path in images),
         "each image must be media/<sha256>.png")
    need(len(images) <= settings["max_images_per_row"], f"at most {settings['max_images_per_row']} images per row")
    need(len(set(images)) == len(images), "the same image is listed twice")
    return _question(row["messages"], len(images))


def _check_manifest(manifest):
    need = data.need
    unknown = set(manifest) - MANIFEST_KEYS
    need(not unknown, f"unknown keys {sorted(unknown)}")
    need(manifest.get("schema") == SCHEMA, f"schema must be {SCHEMA}")
    need(type(manifest.get("private")) is bool, "private must be true or false")
    need(all(isinstance(manifest.get(key, ""), str) for key in ("name", "version", "view"))
         and manifest.get("view", "full") in ("full", "public"), "name, version and view must be text")
    need(manifest.get("view") != "public" or not manifest["private"],
         "a public view must declare private: false")
    settings = manifest.get("settings")
    need(isinstance(settings, dict) and set(settings) == SETTINGS, f"settings must hold exactly {sorted(SETTINGS)}")
    for key in ("max_positions", "max_images_per_row", "image_cell", "max_image_side"):
        need(type(settings[key]) is int and settings[key] > 0, f"settings.{key} must be a positive whole number")
    need(settings["image_cell"] == CELL and settings["max_image_side"] <= MAX_SIDE,
         f"Flash images use cells of {CELL} pixels and sides of at most {MAX_SIDE}")
    need(settings["reasoning_effort"] == "low", "settings.reasoning_effort must be low")
    need(type(settings["mask_thinking"]) is bool, "settings.mask_thinking must be true or false")
    counts = manifest.get("counts")
    need(isinstance(counts, dict) and set(counts) == set(data.SPLITS), "counts must cover train, validation and test")
    for split, count in counts.items():
        need(isinstance(count, dict) and set(count) == {"rows", "groups", "images"}
             and all(type(value) is int and value >= 0 for value in count.values()),
             f"counts.{split} must hold rows, groups and images")
    files = manifest.get("files")
    need(isinstance(files, dict), "files must be an object")
    fixed = {f"{split}.jsonl" for split in data.SPLITS} | {f"eval/{split}.jsonl" for split in HELD_OUT}
    need(fixed <= set(files), f"files does not list {sorted(fixed - set(files))}")
    for name, digest in files.items():
        need(isinstance(digest, str) and SHA256.fullmatch(digest), f"files[{name!r}] is not a SHA-256")
        match = MEDIA.fullmatch(name)
        need(name in fixed or (match and match[1] == digest),
             f"files lists {name!r}, which is no row file, eval file or media/<sha256>.png")


def load_manifest(root, expected_sha256):
    """Return the verified manifest as a dict with schema, private, settings, counts and files.

    The exact bytes of manifest.json must have the given SHA-256 (the release pin). Only the manifest is
    read here; load_verified checks the files it lists.
    """
    root = Path(root)
    data.need(isinstance(expected_sha256, str) and SHA256.fullmatch(expected_sha256),
              "expected_sha256 must be the SHA-256 of manifest.json (64 lower-case hex digits)")
    data.need(not root.is_symlink() and root.is_dir(), "Missing or symlinked release folder")
    try:
        manifest = _json(_read(root / "manifest.json", expected_sha256))
        _check_manifest(manifest)
    except Exception as error:
        raise _located("manifest.json", error) from error
    return manifest


def _load(root, expected_sha256, selected):
    """Read the selected splits. Returns (manifest, {split: rows})."""
    manifest = load_manifest(root, expected_sha256)
    files, settings = manifest["files"], manifest["settings"]
    splits, groups, media, pictures, questions = {}, {}, {}, {}, {}
    ids, prompts = set(), set()
    for split in selected:
        name = f"{split}.jsonl"
        rows = splits[split] = []
        for where, line in _lines(name, _read(root / name, files[name])):
            try:
                row = _json(line)
                first, _ = _check_row(row, split, settings)
                data.need(row["id"] not in ids, "duplicate id")
                ids.add(row["id"])
                data.need(manifest["private"] or row["privacy"] == "public",
                          "a private row in a release whose manifest says private: false")
                data.need(groups.setdefault(data.split_group(row), split) == split,
                          "its split group is also in another split")
                for path in row.get("images", []):
                    if path not in media:
                        data.need(files.get(path) == Path(path).stem, "its image is not listed in the manifest")
                        picture = _check_png(_image_bytes(root, path), settings)
                        data.need(pictures.setdefault(picture, split) == split,
                                  "the same picture is stored a second time in another split")
                        media[path] = split
                    data.need(media[path] == split, "its image is also used by another split")
                prompt = data.prompt_key(row), tuple(row.get("images", []))
                data.need(prompt not in prompts, "duplicate prompt and images")
                prompts.add(prompt)
                # Later tool results and arbitrary call ids cannot make an
                # initial problem independent of its copy in another split.
                question = data.prompt_key({"messages": [first, {}]}), prompt[1]
                data.need(questions.setdefault(question, split) == split,
                          "the same question and images are in another split")
                rows.append(row)
            except Exception as error:
                raise _located(where, error) from error
        found = {"rows": len(rows), "groups": len({data.split_group(row) for row in rows}),
                 "images": sum(len(row.get("images", [])) for row in rows)}
        data.need(rows and manifest["counts"][split] == found,
                  f"{name}: the manifest counts {manifest['counts'][split]} but the file holds {found}")
    if tuple(selected) == data.SPLITS:
        unused = sorted(name for name in files if name.startswith("media/") and name not in media)
        data.need(not unused, f"manifest.json: no row references {unused[:3]}")
    return manifest, splits


def load_verified(root, expected_sha256, *, held_out_only=False):
    """Return {split: [row, ...]} read from exactly the pinned bytes.

    By default verify all splits and media. For a benchmark copy, held_out_only verifies just validation
    and test together, without opening training rows or their media. Neither mode reads grading records.
    """
    return _load(Path(root), expected_sha256, HELD_OUT if held_out_only else data.SPLITS)[1]


def _strings(value, least=0):
    return (isinstance(value, list) and len(value) >= least
            and all(isinstance(item, str) and item.strip() for item in value))


def _check_eval(item, rows):
    need = data.need
    _check_secrets(item)
    unknown = set(item) - EVAL_KEYS
    need(not unknown, f"unknown keys {sorted(unknown)}")
    need(isinstance(item.get("id"), str) and item["id"] in rows, "its id is not a row of this split")
    kind = item.get("answer_type")
    need(kind in ANSWER_TYPES, f"answer_type must be one of {list(ANSWER_TYPES)}")
    missing = [key for key in EVAL_NEEDS[kind] if key not in item]
    need(not missing, f"answer_type {kind} needs {missing}")
    need(_strings(item.get("key_points"), 2) and len(item["key_points"]) <= 8, "key_points must be 2 to 8 statements")
    need("must_not" not in item or _strings(item["must_not"], kind == "abstain"), "must_not must be a list of claims")
    if "numbers" in item:
        need(isinstance(item["numbers"], list) and item["numbers"], "numbers must be a non-empty list")
        for number in item["numbers"]:
            need(isinstance(number, dict) and {"name", "value", "tolerance"} <= set(number)
                 and set(number) <= {"name", "value", "tolerance", "relative", "unit"}
                 and isinstance(number["name"], str) and number["name"].strip()
                 and all(type(number[key]) in (int, float) for key in ("value", "tolerance"))
                 and number["tolerance"] >= 0 and isinstance(number.get("relative", False), bool)
                 and isinstance(number.get("unit", ""), str),
                 "each number needs name, value and tolerance, and optionally relative and unit")
    need("choice" not in item or (isinstance(item["choice"], str) and re.fullmatch(r"[A-Za-z]", item["choice"])),
         "choice must be one option letter")
    need("hidden_tests" not in item or (isinstance(item["hidden_tests"], str) and item["hidden_tests"].strip()),
         "hidden_tests must be Python text")
    need("entry_point" not in item or (isinstance(item["entry_point"], str) and item["entry_point"].isidentifier()),
         "entry_point must name a function")
    need("bytes_hex" not in item or (isinstance(item["bytes_hex"], str)
                                     and re.fullmatch(r"(?:[0-9a-f]{2})+", item["bytes_hex"])),
         "bytes_hex must be lower-case hex bytes")
    if rows[item["id"]].get("images"):
        need(isinstance(item.get("needs_image"), bool), "a row with images needs needs_image, true or false")
        need(_strings(item.get("image_facts", []), item["needs_image"]),
             "image_facts must list what can only be read from the picture")
    else:
        need("needs_image" not in item and "image_facts" not in item,
             "needs_image and image_facts are only for rows with images")


def load_eval(root, expected_sha256, split):
    """Return {row id: eval object} for "validation" or "test", each object as stored (with its id).

    The ids match the rows of the split one to one and every object has the shape its answer type needs.
    Grading data is for the benchmark alone: the training loader never calls this.
    """
    data.need(split in HELD_OUT, "Grading data exists for validation and test only")
    root = Path(root)
    manifest, splits = _load(root, expected_sha256, (split,))
    rows = {row["id"]: row for row in splits[split]}
    name = f"eval/{split}.jsonl"
    data.need(not (root / "eval").is_symlink(), "Missing or symlinked eval folder")
    evals = {}
    for where, line in _lines(name, _read(root / name, manifest["files"][name])):
        try:
            item = _json(line)
            _check_eval(item, rows)
            data.need(item["id"] not in evals, "duplicate id")
            evals[item["id"]] = item
        except Exception as error:
            raise _located(where, error) from error
    missing = sorted(rows.keys() - evals.keys())
    data.need(not missing, f"{name}: no grading data for {missing[:3]}")
    return evals


def as_chat(row, root, *, images="full"):
    """Return {"messages": [...]} plus "tools" when the row has them: an OpenAI chat of what the model sees.

    images="full" sends the row's pictures as inline PNG parts before the question; images="none" sends the
    same text without any picture; a list of media paths sends those pictures instead (same count). The
    markers and the line break after each are removed. Meta, sources, eval data and file paths never appear,
    and the bytes of every picture are hashed again on each call.
    """
    stored = row.get("images", [])
    if isinstance(images, str):
        data.need(images in ("full", "none"), 'images must be "full", "none" or a list of media paths')
        paths = stored if images == "full" else []
    else:
        paths = list(images)
        data.need(len(paths) == len(stored), "replacement images must match the row's image count")
    messages = copy.deepcopy(row["messages"])
    first, text = _question(messages, len(stored))
    if paths:
        parts = [base64.b64encode(_image_bytes(Path(root), path)).decode("ascii") for path in paths]
        first["content"] = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + part}}
                            for part in parts] + [{"type": "text", "text": text}]
    else:
        first["content"] = text
    for message in messages:
        message.pop("learn", None)
    chat = {"messages": messages}
    if row.get("tools"):
        chat["tools"] = copy.deepcopy(row["tools"])
    return chat


# ---------------------------------------------------------------------------------------------------------
# Flash encoding
# ---------------------------------------------------------------------------------------------------------

def versions():
    """Installed versions of the two packages that decide the token ids."""
    from importlib.metadata import version

    return {name: version(name) for name in REFERENCE_VERSIONS}


def load_tokenizer(tekken):
    """Return the Flash tokenizer of the pinned tekken.json in finetuning mode, with an image encoder that
    never resizes. Package versions other than the reference pair only warn; compare encoding digests."""
    import numpy as np
    from mistral_common.protocol.instruct.validator import ValidationMode
    from mistral_common.tokens.tokenizers.image import (
        DATASET_MEAN, DATASET_STD, ImageEncoder, ImageEncoding, image_from_chunk, normalize,
    )
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    found = versions()
    if found != REFERENCE_VERSIONS:
        warnings.warn(f"Installed {found} differ from the reference {REFERENCE_VERSIONS}. "
                      "The token ids are only proven equal when the encoding digests match.", stacklevel=2)
    _read(Path(tekken), TEKKEN_SHA256)
    tok = MistralTokenizer.from_file(str(tekken), mode=ValidationMode.finetuning)

    class ExactEncoder(ImageEncoder):
        """A stored image goes to the model pixel for pixel. Anything that would need a resize is an error,
        so the result cannot depend on the resize kernel of a library version."""

        def __call__(self, chunk):
            image = image_from_chunk(chunk)
            width, height = image.size
            data.need(image.mode == "RGB" and width % CELL == height % CELL == 0
                      and 0 < max(width, height) <= MAX_SIDE, "Refusing to resize or convert an image")
            grid = ([self.special_ids.img] * (width // CELL) + [self.special_ids.img_break]) * (height // CELL)
            grid[-1] = self.special_ids.img_end
            pixels = normalize(np.array(image, dtype=np.float32), DATASET_MEAN, DATASET_STD)
            return ImageEncoding(tokens=grid, image=pixels)

    inst = tok.instruct_tokenizer
    config = inst.image_encoder.image_config
    data.need(config.image_patch_size * config.spatial_merge_size == CELL and config.max_image_size == MAX_SIDE
              and inst.tokenizer.pad_id == PAD, "The tokenizer file does not match the Flash image and padding rules")
    inst.image_encoder = ExactEncoder(config, inst.image_encoder.special_ids)
    return tok


def _check_context(messages, ids, tok):
    """Check every input text, including results reordered to match Flash's ID-free call order."""
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

    inst = tok.instruct_tokenizer
    image = inst.image_encoder.special_ids
    special = {image.img, image.img_end, image.img_break}
    results = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
    expected = []
    for message in messages:
        if message["role"] == "system":
            expected.append((inst.BEGIN_SYSTEM, inst.END_SYSTEM, message["content"]))
        if message["role"] == "user":
            content = message["content"]
            if isinstance(content, list):
                content = "".join(c["text"] for c in content if c["type"] == "text")
            expected.append((inst.BEGIN_INST, inst.END_INST, content))
        for call in message.get("tool_calls", []):
            expected.append((inst.BEGIN_TOOL_RESULTS, inst.END_TOOL_RESULTS, results[call["id"]]))
    offset = 0
    for begin, end, text in expected:
        start = ids.index(begin, offset) + 1
        offset = ids.index(end, start)
        content = [x for x in ids[start:offset] if x not in special]
        rendered = tok.decode(content, special_token_policy=SpecialTokenPolicy.KEEP)
        data.need(rendered == text, "Input round trip failed")


def _labels(row, ids, tok, mask_thinking=False):
    """Check the exact assistant turns in order, including Flash's ID-free tool calls."""
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

    inst = tok.instruct_tokenizer
    eos = inst.tokenizer.eos_id
    turns = [m for m in row["messages"] if m["role"] == "assistant"]
    ends = [i + 1 for i, token in enumerate(ids) if token == eos]
    data.need(len(ends) == len(turns) and ends[-1] == len(ids), "Invalid EOS count or position")
    labels = [IGNORE] * len(ids)
    previous = 0
    for end, turn in zip(ends, turns):
        # Multiple tool results can precede one assistant response. Only the
        # last result ends the context. Never supervise any tool's output.
        start = next((i + 1 for i in range(end - 2, previous - 1, -1)
                      if ids[i] in (inst.END_INST, inst.END_TOOL_RESULTS)), None)
        data.need(start is not None and previous < start < end, "Invalid assistant boundaries")
        text = turn.get("content") or ""
        for call in turn.get("tool_calls", []):
            fn = call["function"]
            args = json.dumps(_json(fn["arguments"]), ensure_ascii=False)
            text += f"[TOOL_CALLS]{fn['name']}[ARGS]{args}"
        # The empty thinking block is the context's last two tokens when it is masked.
        answer = start + 2
        data.need(ids[start:answer] == [inst.BEGIN_THINK, inst.END_THINK]
                  and tok.decode(ids[answer:end], special_token_policy=SpecialTokenPolicy.KEEP) == text + "</s>",
                  "Assistant round trip failed")
        if turn.get("learn", True):
            first = answer if mask_thinking else start
            labels[first:end] = ids[first:end]
        previous = end
    return labels


def encode(row, tokenizer, root, *, max_positions=4096, mask_thinking=False):
    """Return {"input_ids", "labels", "pixel_values"}: inputs and labels already shifted by one position, and
    one normalized float32 [3, H, W] array per image at exactly the stored height and width.

    Low reasoning effort and an empty thinking block in every assistant turn. Every learned assistant turn
    is supervised through its end token; with mask_thinking the two thinking tokens are not. System, user,
    image and tool-result tokens never are. A row above max_positions is an error. Every error is a
    data.DataError of one line that starts with the row's id, also when the tokenizer library refuses the row.
    """
    try:
        return _encode_row(row, tokenizer, root, max_positions, mask_thinking)
    except Exception as error:
        if isinstance(error, data.DataError) and str(error).startswith((f"{row['id']} ", f"{row['id']}: ")):
            raise
        raise _located(row["id"], error) from error


def _encode_row(row, tokenizer, root, max_positions, mask_thinking):
    import numpy as np
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    chat = as_chat(row, root)
    # A turn that only calls tools may come without a content key.
    stored = [_png_size(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))
              for message in chat["messages"] if isinstance(message.get("content"), list)
              for part in message["content"] if part["type"] == "image_url"]
    for message in chat["messages"]:
        if message["role"] == "assistant":
            chunks = [{"type": "thinking", "thinking": ""}]
            if message.get("content"):
                chunks.append({"type": "text", "text": message["content"]})
            message["content"] = chunks
    request = ChatCompletionRequest.from_openai(**chat, continue_final_message=False, reasoning_effort="low")
    encoded = tokenizer.encode_chat_completion(request)
    ids, images = encoded.tokens, encoded.images
    data.need(len(ids) - 1 <= max_positions,
              f"{row['id']} needs {len(ids) - 1} positions, limit is {max_positions}")
    special = tokenizer.instruct_tokenizer.image_encoder.special_ids
    data.need(len(images) == len(stored) == ids.count(special.img_end), "Image count mismatch")
    patches = 0
    offset = 0
    for image, (width, height) in zip(images, stored):
        # No code path may resize: the model sees the stored pixels at the stored size.
        data.need(image.shape == (3, height, width) and image.dtype == np.float32 and np.isfinite(image).all(),
                  f"{row['id']}: pixels of shape {image.shape} differ from the stored {width} x {height} image")
        rows, cols = height // CELL, width // CELL
        grid = ([special.img] * cols + [special.img_break]) * rows
        grid[-1] = special.img_end
        offset = ids.index(special.img, offset)
        data.need(ids[offset:offset + len(grid)] == grid, "Incomplete or out-of-order image grid")
        offset += len(grid)
        patches += rows * cols
    data.need(patches == ids.count(special.img), "Image patch count mismatch")
    _check_context(chat["messages"], ids, tokenizer)
    labels = _labels(row, ids, tokenizer, mask_thinking)
    data.need(len(labels) > labels.count(IGNORE), f"{row['id']} has no supervised token")
    return {"input_ids": ids[:-1], "labels": labels[1:], "pixel_values": images}


def supervised(sample):
    """Number of supervised tokens of one encoded row."""
    return len(sample["labels"]) - sample["labels"].count(IGNORE)


def encoding_digest(samples):
    """SHA-256 over (row id, input ids, labels) of the rows of one split in file order.

    `samples` yields (row id, encoded row). Each row adds one compact JSON line [id, input_ids, labels].
    """
    total = hashlib.sha256()
    for row_id, sample in samples:
        line = json.dumps([row_id, sample["input_ids"], sample["labels"]], separators=(",", ":"))
        total.update(line.encode("ascii") + b"\n")
    return total.hexdigest()


def compare_digests(found, expected, source):
    """Raise when a split encoded here ({split: hex}) has no digest in `expected` or another one."""
    for split, digest in found.items():
        data.need(split in expected, f"{source} holds no encoding digest for {split}")
        data.need(expected[split] == digest,
                  f"Encoding digest mismatch for {split}: {digest} here, {expected[split]} in {source}. "
                  "This tokenizer does not encode the release as the other one did.")


def digests_record(pin, mask_thinking, digests):
    """What `check --write-digests` stores: the digests and everything they depend on."""
    return {"manifest_sha256": pin, "tekken_sha256": TEKKEN_SHA256, "mask_thinking": mask_thinking,
            "versions": versions(), "digests": digests}


def read_digests(path, pin, mask_thinking):
    """Return {split: hex} from a digests file written by `check --write-digests` for this release."""
    record = _json(Path(path).read_bytes())
    data.need(record.get("manifest_sha256") == pin and record.get("tekken_sha256") == TEKKEN_SHA256
              and record.get("mask_thinking") is mask_thinking and isinstance(record.get("digests"), dict),
              f"{Path(path).name} was not written for this release, tokenizer file and thinking mask")
    return record["digests"]


# ---------------------------------------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------------------------------------

def length_blocks(lengths, block, seed):
    """Return row indices as blocks of `block` rows of similar length, in a reproducible shuffled order.

    The block with the longest rows comes first, so that a run that cannot hold them fails at its first
    update. A short block (the shortest rows, when the count is no multiple of `block`) comes last.
    """
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    blocks = [order[i:i + block] for i in range(0, len(order), block)]
    tail = [blocks.pop()] if len(blocks) > 1 and len(blocks[-1]) < block else []
    middle = blocks[1:]
    random.Random(seed).shuffle(middle)
    return blocks[:1] + middle + tail


def padded_positions(lengths, blocks):
    """Positions processed when every row of a block is padded to the block's longest row."""
    return sum(len(block) * max(lengths[i] for i in block) for block in blocks)


def collate(examples, processor=None, *, pad_to=None, pad_multiple=None, tracks=False):
    """Return a batch dict of right-padded "input_ids", "attention_mask" and "labels" tensors; with images
    also "pixel_values" [N, 3, Hmax, Wmax] and "image_sizes" [N, 2]; with tracks=True also "track" [rows].

    The length is the longest row, or pad_to (a number, or "block" for the longest row of the update when
    the dataset was built with order "length"), or the next multiple of pad_multiple. Never truncates.
    """
    import torch

    lengths = [len(ex["input_ids"]) for ex in examples]
    data.need(lengths and min(lengths) > 0, "Empty batch or sequence")
    data.need(pad_to is None or pad_multiple is None, "Use pad_to or pad_multiple, not both")
    size = max(lengths)
    if pad_to == "block":
        data.need(all("block_positions" in ex for ex in examples),
                  'pad_to "block" needs a dataset built with order "length"')
        size = max(ex["block_positions"] for ex in examples)
    elif pad_to is not None:
        data.need(type(pad_to) is int, 'pad_to must be a number of positions or "block"')
        size = pad_to
    elif pad_multiple is not None:
        data.need(type(pad_multiple) is int and pad_multiple > 0, "pad_multiple must be a positive whole number")
        size = -(-size // pad_multiple) * pad_multiple
    data.need(max(lengths) <= size, "Refusing to truncate a sequence")
    shape = (len(examples), size)
    batch = {"input_ids": torch.full(shape, PAD, dtype=torch.long),
             "attention_mask": torch.zeros(shape, dtype=torch.long),
             "labels": torch.full(shape, IGNORE, dtype=torch.long)}
    images = []
    for i, (ex, length) in enumerate(zip(examples, lengths)):
        data.need(length == len(ex["labels"]), "Unaligned targets")
        batch["input_ids"][i, :length] = torch.as_tensor(ex["input_ids"])
        batch["labels"][i, :length] = torch.as_tensor(ex["labels"])
        batch["attention_mask"][i, :length] = 1
        images.extend(ex["pixel_values"])
    if images:
        sizes = [im.shape[-2:] for im in images]
        height, width = map(max, zip(*sizes))
        pixels = torch.zeros((len(images), 3, height, width), dtype=torch.float32)
        for i, (im, (h, w)) in enumerate(zip(images, sizes)):
            pixels[i, :, :h, :w] = torch.as_tensor(im)
        batch.update(pixel_values=pixels, image_sizes=torch.tensor(sizes, dtype=torch.long))
    if tracks:
        batch["track"] = torch.tensor([ex["track"] for ex in examples], dtype=torch.long)
    return batch


class FlashRows:
    """Lazy map-style dataset. Decode only the current sample's pixels in each worker.

    `rows` are the real rows in file order. `items` maps a dataset index to (row index, real). Its length is
    a multiple of `ranks`: the extra entries repeat a row with every label masked, so that all ranks take
    part in an update and no row counts twice.
    """

    def __init__(self, rows, root, tekken, ranks, max_positions, mask_thinking, pin=None,
                 order="file", block=None, seed=0):
        data.need(order in ("file", "length"), 'order must be "file" or "length"')
        self.rows, self.root, self.pin = rows, root, pin
        self.tekken, self.tokenizer = tekken, None
        self.max_positions, self.mask_thinking = max_positions, mask_thinking
        self.ranks, self.order = ranks, order
        self.block_positions = None
        if order == "file":
            self.items = [(i, True) for i in range(len(rows))] + [(0, False)] * (-len(rows) % ranks)
            return
        block = ranks if block is None else block
        data.need(type(block) is int and block > 0 and block % ranks == 0,
                  "global_batch_size must be a multiple of the number of ranks")
        # One pass over the split: every overlength row fails here, before the first update.
        self.lengths = [len(self._encode(row)["input_ids"]) for row in rows]
        self.tokenizer = None  # Each worker process loads its own.
        self.items, self.block_positions = [], []
        for members in length_blocks(self.lengths, block, seed):
            fill = -len(members) % ranks
            self.items += [(i, True) for i in members] + [(members[0], False)] * fill
            self.block_positions += [max(self.lengths[i] for i in members)] * (len(members) + fill)

    def __getstate__(self):
        # The library unpickles its tokenizer from the file, with its own image encoder, which resizes.
        # A worker process that receives a copy loads the tokenizer here, through load_tokenizer.
        return dict(vars(self), tokenizer=None)

    def _encode(self, row):
        if self.tokenizer is None:
            self.tokenizer = load_tokenizer(self.tekken)
        return encode(row, self.tokenizer, self.root, max_positions=self.max_positions,
                      mask_thinking=self.mask_thinking)

    def __len__(self):
        return len(self.items)

    def fingerprint(self):
        """SHA-256 (hex) of everything that decides which row an index holds and how long its update is."""
        state = [self.pin, self.order, self.ranks, self.max_positions, self.mask_thinking, self.items,
                 self.block_positions]
        return hashlib.sha256(json.dumps(state).encode("ascii")).hexdigest()

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        row, real = self.items[index]
        result = self._encode(self.rows[row])
        if not real:
            # Keep the extra ranks in FSDP collectives without counting this
            # example twice. Both loss numerator and row count exclude it.
            result["labels"] = [IGNORE] * len(result["input_ids"])
        result["track"] = TRACKS.index(self.rows[row]["track"])
        if self.block_positions:
            result["block_positions"] = self.block_positions[index]
        return result


def load_rows(split, root, expected_sha256, tekken, ranks=1, max_positions=None, order="file",
              global_batch_size=None, seed=0):
    """NeMo dataset factory. Returns a FlashRows over "train" or "validation" of the pinned release.

    Only the manifest, the selected split and its images are opened; never the test split or the eval files.
    max_positions defaults to the release's own limit and may only lower it. order "length" groups rows of
    similar length into blocks of global_batch_size (see length_blocks); use it with an unshuffled loader.
    """
    data.need(split in ("train", "validation"), "Training loaders cannot open the test split")
    manifest, splits = _load(Path(root), expected_sha256, (split,))
    return _dataset(manifest, splits, split, root, expected_sha256, tekken, ranks, max_positions,
                    order, global_batch_size, seed)


def _dataset(manifest, splits, split, root, expected_sha256, tekken, ranks=1, max_positions=None, order="file",
             global_batch_size=None, seed=0):
    """Return the requested FlashRows from splits already validated together."""
    data.need(type(ranks) is int and ranks > 0, "Invalid data parallel size")
    settings = manifest["settings"]
    limit = settings["max_positions"] if max_positions is None else max_positions
    data.need(type(limit) is int and 0 < limit <= settings["max_positions"],
              f"max_positions must be positive and at most the release's {settings['max_positions']}")
    return FlashRows(splits[split], Path(root), Path(tekken), ranks, limit, settings["mask_thinking"],
                     expected_sha256, order, global_batch_size, seed)


# ---------------------------------------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------------------------------------

def row_count(labels):
    return int((labels != IGNORE).any(dim=1).sum().item())


def loss_parts(logits, labels):
    """Return (sum of token cross-entropy per row, supervised tokens per row), both of shape [rows].

    The supervised positions are selected before the cast to float32 and before the cross-entropy, so no
    copy of the full [rows, positions, vocabulary] logits is made.
    """
    import torch
    from torch.nn.functional import cross_entropy

    data.need(labels.ndim == 2 and logits.shape[:-1] == labels.shape, "Incompatible logits and labels")
    mask = labels != IGNORE
    tokens = cross_entropy(logits[mask].float(), labels[mask], reduction="none")
    rows = mask.nonzero(as_tuple=True)[0]
    sums = torch.zeros(labels.shape[0], dtype=tokens.dtype, device=tokens.device).index_add(0, rows, tokens)
    return sums, mask.sum(dim=1)


def conversation_loss(logits, labels, denominator=None):
    """Mean token CE within each conversation, then mean over nonpadding conversations (a scalar tensor)."""
    sums, counts = loss_parts(logits, labels)
    if denominator is None:
        denominator = int((counts > 0).sum().item())
    data.need(denominator > 0, "No real conversations in this step")
    return (sums / counts.clamp_min(1)).sum() / denominator


def _inputs(model, batch):
    """The batch entries that the model's forward accepts; never the targets or the track."""
    import inspect

    inputs = {key: value for key, value in batch.items() if key not in ("labels", "track")}
    accepted = inspect.signature(getattr(model, "forward", model)).parameters
    if any(p.kind is p.VAR_KEYWORD for p in accepted.values()):
        return inputs
    missing = {"pixel_values", "image_sizes"}.intersection(inputs).difference(accepted)
    data.need(not missing, f"Model forward cannot accept required image inputs {sorted(missing)}")
    return {key: value for key, value in inputs.items() if key in accepted}


def forward_parts(model, batch):
    """One Flash forward without targets. Returns loss_parts of its next-token logits."""
    outputs = model(**_inputs(model, batch))
    return loss_parts(getattr(outputs, "logits", outputs), batch["labels"])


def forward_loss(model, batch, denominator=None):
    """One Flash forward. The model receives no targets and does no additional label shift."""
    outputs = model(**_inputs(model, batch))
    return conversation_loss(getattr(outputs, "logits", outputs), batch["labels"], denominator)


def track_totals(sums, counts, track):
    """Return a float64 [tracks, 4] tensor to add up over batches and ranks.

    Columns: sum of the rows' mean loss, rows, sum of token loss, tokens. Rows without a supervised token
    (padding) add nothing.
    """
    import torch

    real = counts > 0
    sums, counts = sums[real].double().cpu(), counts[real].double().cpu()
    parts = torch.stack([sums / counts, torch.ones_like(sums), sums, counts], dim=1)
    return torch.zeros(len(TRACKS), 4, dtype=torch.float64).index_add_(0, track[real].cpu(), parts)


def validation_metrics(totals):
    """Return a flat dict from summed track_totals: "val_loss" (mean over conversations of their mean token
    loss), "val_loss_token" (mean over tokens), "conversations" and "num_label_tokens", and the same four
    with the suffix _knowledge, _development and _debugging. A track without rows has counts only."""
    metrics = {}
    for suffix, (means, rows, tokens_loss, tokens) in [("", totals.sum(dim=0).tolist())] + [
            (f"_{track}", values) for track, values in zip(TRACKS, totals.tolist())]:
        metrics[f"conversations{suffix}"] = int(rows)
        metrics[f"num_label_tokens{suffix}"] = int(tokens)
        if rows:
            metrics[f"val_loss{suffix}"] = means / rows
            metrics[f"val_loss_token{suffix}"] = tokens_loss / tokens
    return metrics


# ---------------------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------------------

def _summary(split, rows, samples):
    """Counts and the encoding digest of one split from its encoded rows in file order."""
    return {"split": split, "rows": len(rows), "images": sum(len(row.get("images", [])) for row in rows),
            "supervised_tokens": sum(supervised(sample) for sample in samples),
            "longest": max(len(sample["input_ids"]) for sample in samples),
            "encoding_sha256": encoding_digest((row["id"], sample) for row, sample in zip(rows, samples))}


def _compare(args, digests, pin, mask_thinking):
    """Apply --digests (must cover every split encoded here) and --expect-digest (only the splits it names)."""
    if args.digests:
        compare_digests(digests, read_digests(args.digests, pin, mask_thinking), args.digests.name)
    named = dict(item.partition("=")[::2] for item in getattr(args, "expect_digest", None) or [])
    data.need(set(named) <= set(digests), "--expect-digest names a split that was not encoded")
    compare_digests({split: digests[split] for split in named}, named, "--expect-digest")


def check(args):
    """Check the whole release with its grading data; with --tekken also encode every row and print each
    split's counts and encoding digest. Returns the exit status."""
    manifest, splits = _load(args.root, args.sha256, data.SPLITS)
    settings = manifest["settings"]
    answers = {split: load_eval(args.root, args.sha256, split) for split in HELD_OUT}
    data.need(args.tekken or not (args.digests or args.expect_digest or args.write_digests),
              "Encoding digests need --tekken")
    tokenizer = load_tokenizer(args.tekken) if args.tekken else None
    digests = {}
    for split, rows in splits.items():
        report = {"split": split, "rows": len(rows), "images": sum(len(row.get("images", [])) for row in rows)}
        if tokenizer:
            samples = []
            for row in rows:
                sample = encode(row, tokenizer, args.root, max_positions=settings["max_positions"],
                                mask_thinking=settings["mask_thinking"])
                if args.check_batches:
                    batch = collate([sample])
                    data.need(batch["labels"][0].tolist() == sample["labels"]
                              and len(batch.get("image_sizes", [])) == len(sample["pixel_values"]),
                              f"{row['id']}: the batch changed the labels or the images")
                samples.append(dict(sample, pixel_values=None))
            report = dict(_summary(split, rows, samples), batches_checked=args.check_batches)
            digests[split] = report["encoding_sha256"]
        if split in answers:
            report["answer_types"] = {kind: sum(item["answer_type"] == kind for item in answers[split].values())
                                      for kind in ANSWER_TYPES}
        print(json.dumps(report), flush=True)
    if tokenizer:
        _compare(args, digests, args.sha256, settings["mask_thinking"])
        if args.write_digests:
            with args.write_digests.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(digests_record(args.sha256, settings["mask_thinking"], digests),
                                        indent=1) + "\n")
    return 0


def _config_problems(cfg, options):
    """What is wrong in a recipe configuration before any data is read (a list of sentences)."""
    problems = []

    def expect(condition, message):
        if not condition:
            problems.append(message)

    steps, train = cfg["step_scheduler"], options["train"]
    world, local, ranks = steps["global_batch_size"], steps["local_batch_size"], train.get("ranks", 1)
    for split, source, loader in (("train", cfg["dataset"], cfg["dataloader"]),
                                  ("validation", cfg["validation_dataset"], cfg["validation_dataloader"])):
        expect(source.get("_target_") == "multimodal.load_rows" and source.get("split") == split,
               f"{split}: the dataset must be multimodal.load_rows with split {split}")
        expect(loader["collate_fn"].get("_target_") == "multimodal.collate",
               f"{split}: the loader must collate with multimodal.collate")
        expect(loader.get("drop_last", False) is False, f"{split}: drop_last must be false to keep every row")
        unknown = set(loader["collate_fn"]) - {"_target_", "pad_to", "pad_multiple", "tracks"}
        expect(not unknown, f"{split}: multimodal.collate takes no {sorted(unknown)}")
    for key in ("root", "expected_sha256", "tekken", "ranks", "max_positions"):
        expect(train.get(key) == options["validation"].get(key), f"dataset and validation_dataset disagree on {key}")
    expect(all(type(n) is int and n > 0 for n in (world, local, ranks)) and world % (ranks * local) == 0,
           f"global_batch_size {world} must be a multiple of {ranks} ranks times local_batch_size {local}")
    every = steps.get("val_every_steps")
    expect(steps.get("validate_on_checkpoint") is True and steps.get("save_checkpoint_every_epoch") is True
           and type(every) is int and every > 0 and steps.get("ckpt_every_steps") == every,
           "step_scheduler needs validate_on_checkpoint and save_checkpoint_every_epoch true and equal "
           "val_every_steps and ckpt_every_steps: every validation is a checkpoint that may be the one kept")
    passes = steps.get("num_epochs")
    expect(type(passes) is int and passes > 0, "step_scheduler.num_epochs must be a positive whole number")
    if train.get("order") == "length":
        expect(train.get("global_batch_size") == world,
               "dataset.global_batch_size must equal step_scheduler.global_batch_size for order length")
        expect(cfg["dataloader"].get("shuffle") is False,
               "dataloader.shuffle must be false for order length: the dataset fixes the order")
        pad_to = cfg["dataloader"]["collate_fn"].get("pad_to")
        expect(pad_to == "block" or type(pad_to) is int,
               'with order length the train loader must pad with pad_to: block or a number of positions')
    expect(cfg["validation_dataloader"].get("shuffle") is False, "validation_dataloader.shuffle must be false")
    expect(cfg["validation_dataloader"]["collate_fn"].get("tracks") is True,
           "the validation loader must collate with tracks: true")
    shards = cfg.get("distributed", {})
    expect(shards.get("cp_size") == 1 and shards.get("pp_size") == 1 and "packed_sequence" not in cfg,
           "the recipe needs unpacked rows and distributed.cp_size and pp_size of 1")
    expect(shards.get("multimodal", {}).get("frozen_sharding") == "root"
           and shards.get("moe", {}).get("wrap_outer_model") is True,
           "distributed.multimodal.frozen_sharding must be root and distributed.moe.wrap_outer_model true")
    expect(cfg.get("model", {}).get("build_vision_tower") is True, "model.build_vision_tower must be true")
    return problems


def _rank_batches(rows, ranks, local):
    """Dataset indices of every local batch, as a distributed sampler without shuffling deals them."""
    for rank in range(ranks):
        mine = range(rank, len(rows), ranks)
        yield from (mine[start:start + local] for start in range(0, len(mine), local))


def preflight(args):
    """Build both datasets as the recipe will, encode and collate every training and validation row, and
    print rows, images, supervised tokens, the longest row, padding and the updates per pass. "positions" are
    those of the real rows; "padded_positions" is everything the ranks would process in one pass.

    Returns the exit status: 0 only when neither the configuration nor the release shows a problem.
    """
    import yaml

    # Everything the configuration is asked for is read here, so that a file that is no YAML, lacks a
    # section or holds another kind of value gives one line, like any other problem.
    try:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise data.DataError(f"{args.config.name} is not valid YAML ({error})") from None
    data.need(isinstance(cfg, dict), f"{args.config.name} holds no settings")
    try:
        options, collators = {}, {}
        for split, key in (("train", ""), ("validation", "validation_")):
            options[split] = {name: value for name, value in cfg[key + "dataset"].items() if name != "_target_"}
            for name, value in (("root", args.root), ("expected_sha256", args.sha256), ("tekken", args.tekken)):
                if value is not None:
                    options[split][name] = value
            collators[split] = {name: value for name, value in cfg[key + "dataloader"]["collate_fn"].items()
                                if name != "_target_"}
        problems = _config_problems(cfg, options)
        steps = cfg["step_scheduler"]
        world, local, ranks = steps["global_batch_size"], steps["local_batch_size"], options["train"].get("ranks", 1)
        every, passes = steps["val_every_steps"], steps["num_epochs"]
        warmup = (cfg.get("lr_scheduler") or {}).get("lr_warmup_steps", 0)
    except KeyError as error:
        raise data.DataError(f"the configuration has no {error}") from None
    except (TypeError, AttributeError) as error:
        raise data.DataError(f"the configuration is not what the recipe reads ({error})") from None
    if problems:
        for problem in problems:
            print(f"multimodal.py: problem: {problem}", file=sys.stderr)
        return 1
    # Check for leakage between the two available splits. The host need not have the test set or rubrics.
    train = options["train"]
    data.need(isinstance(train.get("root"), str) and train["root"] and train.get("expected_sha256"),
              "dataset needs root and expected_sha256")
    manifest, splits = _load(Path(train["root"]), train["expected_sha256"], ("train", "validation"))
    digests = {}
    for split, arguments in collators.items():
        try:
            rows = _dataset(manifest, splits, **options[split])
        except TypeError as error:
            raise data.DataError(f"{split}: the dataset options do not fit multimodal.load_rows ({error})") from None
        samples, real, padded = {}, 0, 0
        for indices in _rank_batches(rows, ranks, local):
            members = [rows[index] for index in indices]
            batch = collate(members, **arguments)
            width = batch["input_ids"].shape[1]
            data.need(width <= rows.max_positions,
                      f"{split}: a batch of {width} positions exceeds the limit of {rows.max_positions}")
            data.need(int(batch["attention_mask"].sum()) == sum(len(member["input_ids"]) for member in members)
                      and len(batch.get("image_sizes", [])) == sum(len(m["pixel_values"]) for m in members),
                      f"{split}: a batch lost tokens or images")
            padded += batch["input_ids"].numel()
            for index, member in zip(indices, members):
                if rows.items[index][1]:
                    real += len(member["input_ids"])
                    samples[rows.items[index][0]] = dict(member, pixel_values=None)
        data.need(sorted(samples) == list(range(len(rows.rows))), f"{split}: the loader skips or repeats a row")
        report = _summary(split, rows.rows, [samples[index] for index in range(len(rows.rows))])
        report.update(order=rows.order, padding_rows=len(rows) - len(rows.rows), positions=real,
                      padded_positions=padded, padding_share=round(1 - real / padded, 4))
        digests[split] = report["encoding_sha256"]
        print(json.dumps(report), flush=True)
        if split == "train":
            updates, pin, mask_thinking = -(-len(rows) // world), rows.pin, rows.mask_thinking
    _compare(args, digests, pin, mask_thinking)
    # NeMo validates after every val_every_steps updates and once more at the end of each pass.
    print(json.dumps({"ranks": ranks, "global_batch_size": world, "local_batch_size": local,
                      "updates_per_pass": updates, "passes": passes, "updates": updates * passes,
                      "validations_per_pass": -(-updates // every), "warmup_updates": warmup,
                      "versions": versions()}), flush=True)
    data.need(-(-updates // every) >= 2,
              f"val_every_steps {every} validates fewer than twice in a pass of {updates} updates")
    data.need(type(warmup) is int and 0 <= warmup < updates * passes,
              f"lr_warmup_steps {warmup} is not shorter than the run of {updates * passes} updates")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("check", help="check a release; with --tekken also encode it")
    p.add_argument("root", type=Path)
    p.add_argument("sha256", help="independently reviewed SHA-256 of manifest.json")
    p.add_argument("--tekken", type=Path, help="also encode every conversation with the Flash tokenizer")
    p.add_argument("--check-batches", action="store_true", help="also collate on CPU with PyTorch")
    p.add_argument("--write-digests", type=Path, metavar="FILE", help="write the encoding digests to a new file")
    p.add_argument("--digests", type=Path, metavar="FILE", help="compare with a file from --write-digests")
    p.add_argument("--expect-digest", action="append", metavar="SPLIT=SHA256")
    p.set_defaults(run=check)
    p = commands.add_parser("preflight", help="check a recipe configuration against its release, without a GPU")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--root", help="release folder, instead of the one in the configuration")
    p.add_argument("--sha256", help="release pin, instead of the one in the configuration")
    p.add_argument("--tekken", help="tokenizer file, instead of the one in the configuration")
    p.add_argument("--digests", type=Path, metavar="FILE", help="compare with a file from check --write-digests")
    p.set_defaults(run=preflight)
    args = parser.parse_args(argv)
    if args.command == "check" and args.check_batches and not args.tekken:
        parser.error("--check-batches requires --tekken")
    try:
        return args.run(args)
    except (data.DataError, OSError) as error:
        print(f"multimodal.py: error: {' '.join(str(error).split())}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
