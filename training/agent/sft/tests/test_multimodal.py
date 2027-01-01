"""The shared reader and checker of schema xiaobots-marine-v2, on the sample release and synthetic variants."""

import base64
import contextlib
import copy
import io
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from marine_fixture import SAMPLE, TOOL, Release, call, mm, png, row, sample_pin, sha


def chunk(kind, body, crc=None):
    crc = zlib.crc32(kind + body) if crc is None else crc
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)


def raw_png(width=28, height=28, depth=8, colour=2, extra=b"", crc=None):
    """A PNG written by hand, to make the kinds that an image library will not save."""
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[colour]
    rows = (b"\x00" + bytes(width * channels * depth // 8)) * height if width * height < 10**6 else b"\x00"
    header = struct.pack(">IIBBBBB", width, height, depth, colour, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + extra + chunk(b"IDAT", zlib.compress(rows), crc)
            + chunk(b"IEND", b""))


class ReaderTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.release = Release(self.root)
        self.splits = self.release.splits
        self.train = self.splits["train"][0]

    def fails(self, pattern, **changes):
        """The release is refused with one line that matches the pattern."""
        pin = self.release.pin(**changes)
        with self.assertRaisesRegex(mm.data.DataError, pattern) as caught:
            mm.load_verified(self.root, pin)
        self.assertNotIn("\n", str(caught.exception))
        return str(caught.exception)

    def with_tool(self):
        self.train["tools"] = [copy.deepcopy(TOOL)]
        self.train["messages"][1:1] = [call("call00001", 15),
                                       {"role": "tool", "tool_call_id": "call00001", "content": '{"value": 177}'}]

    @unittest.skipUnless(SAMPLE, "Set XIAOBOTS_SAMPLE_RELEASE to the sample release")
    def test_sample_release(self):
        pin = sample_pin()
        manifest = mm.load_manifest(SAMPLE, pin)
        self.assertEqual(manifest["schema"], mm.SCHEMA)
        self.assertEqual(manifest["settings"]["max_positions"], 4096)
        self.assertIs(manifest["settings"]["mask_thinking"], True)
        splits = mm.load_verified(SAMPLE, pin)
        self.assertEqual({split: len(rows) for split, rows in splits.items()},
                         {"train": 6, "validation": 3, "test": 4})
        self.assertEqual({split: manifest["counts"][split]["rows"] for split in splits},
                         {"train": 6, "validation": 3, "test": 4})
        rows = {r["id"]: r for rows in splits.values() for r in rows}
        # A tool trace, a multi-turn row, a system message and one and two pictures are all accepted.
        self.assertEqual([m["role"] for m in rows["sample-04"]["messages"]], ["user", "assistant", "tool", "assistant"])
        self.assertEqual(len(rows["sample-05"]["messages"]), 4)
        self.assertEqual(rows["sample-06"]["messages"][0]["role"], "system")
        self.assertEqual([len(rows[i].get("images", [])) for i in ("sample-01", "sample-02", "sample-03")], [0, 1, 2])
        kinds = set()
        for split in mm.HELD_OUT:
            answers = mm.load_eval(SAMPLE, pin, split)
            self.assertEqual(list(answers), [r["id"] for r in splits[split]])
            self.assertTrue(all(item["id"] == key and item["key_points"] for key, item in answers.items()))
            kinds |= {item["answer_type"] for item in answers.values()}
        self.assertEqual(kinds, set(mm.ANSWER_TYPES))
        for r in rows.values():
            chat = mm.as_chat(r, SAMPLE)
            self.assertEqual(set(chat), {"messages", "tools"} if "tools" in r else {"messages"})
            self.assertEqual([m["role"] for m in chat["messages"]], [m["role"] for m in r["messages"]])
            text = json.dumps(mm.as_chat(r, SAMPLE, images="none"))
            for hidden in ("media/", "<image>", "meta", "derived", r["concept"], r["id"]):
                self.assertNotIn(hidden, text)
            first = next(m for m in chat["messages"] if m["role"] == "user")["content"]
            if r.get("images"):
                sent = [base64.b64decode(part["image_url"]["url"].split(",")[1]) for part in first[:-1]]
                self.assertEqual(sent, [(Path(SAMPLE) / name).read_bytes() for name in r["images"]])
                self.assertEqual(first[-1]["type"], "text")
                self.assertFalse(first[-1]["text"].startswith(("\n", " ")))
            else:
                self.assertEqual(first, next(m for m in r["messages"] if m["role"] == "user")["content"])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(mm.main(["check", SAMPLE, pin]), 0)
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([(line["split"], line["rows"], line["images"]) for line in lines],
                         [("train", 6, 3), ("validation", 3, 2), ("test", 4, 1)])

    def test_pinned_bytes_and_no_symlinks(self):
        self.train["messages"][0]["content"] = "One\u2028two"
        pin = self.release.pin()
        self.assertEqual(mm.load_verified(self.root, pin), self.splits)
        self.assertEqual(mm.as_chat(self.train, self.root), {"messages": self.train["messages"]})
        for wrong, pattern in (("0" * 64, "SHA-256 mismatch for manifest.json"), ("REPLACE_ME", "64 lower-case hex"),
                               (pin.upper(), "64 lower-case hex"), (None, "64 lower-case hex")):
            with self.assertRaisesRegex(mm.data.DataError, pattern):
                mm.load_verified(self.root, wrong)
        (self.root / "test.jsonl").write_text("{}")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for test.jsonl"):
            mm.load_verified(self.root, pin)
        pin = self.release.pin()
        target = self.root / "train.jsonl"
        target.rename(self.root / "moved.jsonl")
        target.symlink_to(self.root / "moved.jsonl")
        with self.assertRaisesRegex(ValueError, "symlinked train.jsonl"):
            mm.load_verified(self.root, pin)
        link = self.root.with_name(self.root.name + "-link")
        link.symlink_to(self.root, target_is_directory=True)
        self.addCleanup(link.unlink)
        with self.assertRaisesRegex(ValueError, "symlinked release folder"):
            mm.load_manifest(link, pin)

    def test_manifest_rules(self):
        self.release.pin()
        for changes, pattern in (
                ({"schema": "xiaobots-marine-v1"}, "schema must be xiaobots-marine-v2"),
                ({"private": "yes"}, "private must be true or false"),
                ({"private": None}, "private must be true or false"),
                ({"view": "partial"}, "name, version and view"),
                ({"view": "public", "private": True}, "a public view must declare private: false"),
                ({"note": "x"}, r"unknown keys \['note'\]"),
                ({"settings__mask_thinking": None}, "settings must hold exactly"),
                ({"settings__mask_thinking": "true"}, "mask_thinking must be true or false"),
                ({"settings__dropout": 0.1}, "settings must hold exactly"),
                ({"settings__image_cell": 14}, "cells of 28 pixels"),
                ({"settings__max_image_side": 2048}, "at most 1540"),
                ({"settings__reasoning_effort": "high"}, "reasoning_effort must be low"),
                ({"settings__max_positions": 4096.0}, "max_positions must be a positive whole number"),
                ({"counts__train__rows": 3}, "manifest counts .* but the file holds"),
                ({"counts__test": None}, "counts must cover"),
                ({"files__eval/test.jsonl": None}, "does not list"),
                ({"files__notes.txt": "0" * 64}, "no row file, eval file or media"),
                ({"files__train.jsonl": "abc"}, "not a SHA-256"),
                ({"files__media/" + "1" * 64 + ".png": "1" * 64}, "no row references")):
            with self.subTest(changes=changes):
                message = self.fails(pattern, **changes)
                self.assertTrue(message.startswith(("manifest.json: ", "train.jsonl: ")), message)
        # The manifest alone is enough for load_manifest; a public view is a boolean false, not an error.
        public = mm.load_manifest(self.root, self.release.pin(private=False, view="public"))
        self.assertIs(public["private"], False)
        self.assertEqual(set(public), {"schema", "name", "version", "view", "private", "settings", "counts", "files"})
        self.train["privacy"] = "private"
        self.fails("train.jsonl line 1: a private row in a release whose manifest says private: false", private=False)
        raw = (self.root / "manifest.json").read_bytes().replace(b'"schema"', b'"private": true, "schema"', 1)
        (self.root / "manifest.json").write_bytes(raw)
        with self.assertRaisesRegex(mm.data.DataError, "manifest.json: repeated JSON key"):
            mm.load_manifest(self.root, sha(raw))

    def test_closed_keys_and_tags(self):
        for task_type in mm.TASK_TYPES:
            self.train["task_type"] = task_type
            self.assertEqual(mm.load_verified(self.root, self.release.pin())["train"][0]["task_type"], task_type)
        self.assertEqual(len(mm.TASK_TYPES), 7)
        self.train["domain"] = "a domain that no list names"
        mm.load_verified(self.root, self.release.pin())
        for change, pattern in (
                ({"image": ["media/x.png"]}, r"unknown keys \['image'\]"),
                ({"eval": {"answer_type": "points"}}, r"unknown keys \['eval'\]"),
                ({"notes": "Bearer " + "a" * 30}, "unknown keys"),
                ({"task_type": "essay"}, "task_type must be one of"),
                ({"task_type": ["concept"]}, "task_type must be one of"),
                ({"track": "unknown"}, "track must be one of"),
                ({"privacy": "secret"}, "privacy must be"),
                ({"domain": " "}, "domain is empty"),
                ({"id": 7}, "id must be text"),
                ({"meta": ["origin"]}, "meta must be an object"),
                ({"sources": []}, "sources must be a non-empty list"),
                ({"sources": [{"source": "a"}]}, "must contain source and locator"),
                ({"concept": "Bearer " + "a" * 30}, "looks like it contains a bearer token"),
                ({"meta": {"origin": "-----BEGIN RSA PRIVATE KEY-----"}}, "looks like it contains a private key"),
                ({"id": "test-1"}, "test.jsonl line 1: duplicate id"),
                ({"split_group": " TEST-1 "}, "test.jsonl line 1: its split group is also in another split"),
                ({"messages": copy.deepcopy(self.splits["test"][0]["messages"])},
                 "test.jsonl line 1: duplicate prompt and images")):
            with self.subTest(change=change):
                self.splits["train"][0] = dict(self.train, **change)
                self.assertIn(" line 1: ", self.fails(pattern))
        for key in ("id", "split_group", "concept", "task_type", "track", "domain", "privacy", "sources",
                    "messages", "meta"):
            self.splits["train"][0] = {k: v for k, v in self.train.items() if k != key}
            self.fails(rf"train.jsonl line 1: missing keys \['{key}'\]")

    def test_system_multi_turn_and_tool_traces(self):
        self.with_tool()
        self.train["messages"][1]["tool_calls"].append(
            {"id": "call00002", "type": "function", "function": {"name": "read_register", "arguments": '{"address": 1}'}})
        self.train["messages"].insert(2, {"role": "tool", "tool_call_id": "call00002", "content": "0"})
        self.train["messages"][0:0] = [{"role": "system", "content": "Answer briefly."}]
        self.train["messages"] += [{"role": "user", "content": "And the next one?"},
                                   {"role": "assistant", "content": "Context only.", "learn": False},
                                   {"role": "user", "content": "Go on."}, {"role": "assistant", "content": "Done."}]
        pin = self.release.pin()
        loaded = mm.load_verified(self.root, pin)["train"][0]
        self.assertEqual(loaded, self.train)
        chat = mm.as_chat(loaded, self.root)
        self.assertEqual(chat["tools"], [TOOL])
        self.assertEqual(len(chat["messages"]), 10)
        self.assertNotIn("learn", json.dumps(chat))
        self.assertEqual(loaded["messages"][7]["learn"], False)

        good = copy.deepcopy(self.train)

        def broken(change):
            self.splits["train"][0] = bad = copy.deepcopy(good)
            change(bad["messages"])
            return bad

        for change, pattern in (
                (lambda m: m[2].update(tool_calls=None), "message 3: tool_calls must be a non-empty list"),
                (lambda m: m[2].update(tool_calls=[]), "tool_calls must be a non-empty list"),
                (lambda m: m[2].update(tool_calls="read"), "tool_calls must be a non-empty list"),
                (lambda m: m[2]["tool_calls"][0].update(index=0), "unexpected fields in a tool call"),
                (lambda m: m[2]["tool_calls"][0]["function"].update(arguments={"address": 15}), "JSON string"),
                (lambda m: m[2]["tool_calls"][0]["function"].update(arguments='{"address": 1, "address": 2}'),
                 "repeated JSON key"),
                (lambda m: m[2]["tool_calls"][0]["function"].update(arguments='{"address": "x"}'), "must be integer"),
                (lambda m: m[2]["tool_calls"][1].update(id="call00001"), "share an id"),
                (lambda m: m[3].update(tool_call_id="unknown"), "does not answer an open tool call"),
                (lambda m: m.pop(4), "expected tool"),
                (lambda m: m[5].update(reasoning_content="Think."), r"message 6: unknown keys \['reasoning_content'\]"),
                (lambda m: m[5].update(content="Yes. "), "message 6: assistant text has leading or trailing white space"),
                (lambda m: m[5].update(content="\nYes."), "message 6: assistant text has leading or trailing white space"),
                (lambda m: m[5].update(content=""), "message 6 is empty"),
                (lambda m: m[5].update(content=["Yes."]), "message 6 must be text"),
                (lambda m: m[1].update(name="operator"), r"message 2: unknown keys \['name'\]"),
                (lambda m: m[1].update(content=[{"type": "text", "text": "x"}]), "message 2 must be text"),
                (lambda m: m[-1].update(learn=False), "last message must be a learned assistant message"),
                (lambda m: m.pop(), "last message must be a learned assistant message"),
                (lambda m: m.insert(5, {"role": "system", "content": "Late."}), "message 6 is from 'system'"),
                (lambda m: m.append(5), "message 11 must be a JSON object")):
            with self.subTest(pattern=pattern):
                broken(change)
                self.assertIn("train.jsonl line 1: ", self.fails(pattern))
        broken(lambda m: None)["tools"][0]["function"]["examples"] = []
        self.fails("unexpected fields in a tool definition")
        broken(lambda m: None)["tools"] = {"read_register": {}}
        self.fails("tools must be a list of function definitions")
        # The last message is an answer, never a tool call.
        self.splits["train"][0] = row("train-1", "Read it.")
        self.splits["train"][0].update(tools=[TOOL], messages=[{"role": "user", "content": "Read it."}, call("call00009", 1)])
        self.fails("unanswered tool calls")

    def test_benchmark_copy_excludes_train_but_checks_held_out_splits_together(self):
        pin = self.release.pin()
        (self.root / "train.jsonl").unlink()
        self.assertEqual(mm.load_verified(self.root, pin, held_out_only=True),
                         {split: self.splits[split] for split in mm.HELD_OUT})
        with self.assertRaisesRegex(mm.data.DataError, "Missing or symlinked train.jsonl"):
            mm.load_verified(self.root, pin)
        self.splits["validation"][0]["split_group"] = " TEST-1 "
        with self.assertRaisesRegex(mm.data.DataError, "split group is also in another split"):
            mm.load_verified(self.root, self.release.pin(), held_out_only=True)

    def test_held_out_rows(self):
        held = self.splits["validation"][0]
        held["messages"].insert(0, {"role": "system", "content": "Answer in one sentence."})
        self.assertEqual(mm.load_verified(self.root, self.release.pin())["validation"][0], held)
        held["messages"] += [{"role": "user", "content": "More?"}, {"role": "assistant", "content": "No."}]
        self.fails("validation.jsonl line 1: a held-out row has one user turn, one assistant turn")
        del held["messages"][3:]
        held["tools"] = [TOOL]
        self.fails("validation.jsonl line 1: a held-out row has one user turn, one assistant turn")

    def test_marker_rule(self):
        one, two = self.release.image(colour="red"), self.release.image(colour="blue")
        self.train.update(images=[one, two])
        first = self.train["messages"][0]
        first["content"] = "<image>\n<image>\nCompare both views."
        pin = self.release.pin()
        loaded = mm.load_verified(self.root, pin)["train"][0]
        parts = mm.as_chat(loaded, self.root)["messages"][0]["content"]
        self.assertEqual([part["type"] for part in parts], ["image_url", "image_url", "text"])
        self.assertEqual(parts[-1], {"type": "text", "text": "Compare both views."})
        for content in ("<image><image>\nCompare both views.", "<image> <image>\nCompare both views.",
                        "<image>\n<image> Compare both views.", "<image>\nCompare <image>\nboth views.",
                        "\n<image>\n<image>\nCompare both views.", "Compare both views.\n<image>\n<image>",
                        "<image>\n<image>\n<image>\nCompare both views.", "<image>\nCompare both views.",
                        "<image>\r\n<image>\r\nCompare both views."):
            with self.subTest(content=content):
                first["content"] = content
                self.fails(r'train.jsonl line 1: the first user message must start with one "<image>\\n" per image')
        first["content"] = "<image>\n<image>\n \n"
        self.fails("no text after the image markers")
        first["content"] = "<image>\n<image>\nCompare both views."
        for change in (lambda: self.train["messages"][1].update(content="See <image> above."),
                       lambda: self.train["messages"].extend([{"role": "user", "content": "<image>\nAnd this?"},
                                                              {"role": "assistant", "content": "Yes."}]),
                       lambda: self.train["messages"].insert(0, {"role": "system", "content": "Use <image>."})):
            saved = copy.deepcopy(self.train["messages"])
            change()
            self.fails("may only stand at the start of the first user message")
            self.train["messages"][:] = saved
        text = self.splits["train"][1]
        text["messages"][0]["content"] = "<image>\nWhat is this?"
        self.fails("train.jsonl line 2: the first user message must start with")
        text["messages"][0]["content"] = "What is this?"
        for images, pattern in (([], "non-empty list"), ("media/x.png", "non-empty list"),
                                (["../test.png", two], "media/<sha256>.png"),
                                (["https://example.com/x.png", two], "media/<sha256>.png"),
                                (["media/abc.png", two], "media/<sha256>.png"), ([1, two], "media/<sha256>.png")):
            with self.subTest(images=images):
                self.train["images"] = images
                self.fails(pattern)
        first["content"] = "<image>\n<image>\n<image>\nCompare."
        self.train["images"] = [one, two, self.release.image(colour="green")]
        self.fails("at most 2 images per row")
        first["content"] = "<image>\n<image>\nCompare."
        self.train["images"] = [one, one]
        self.fails("the same image is listed twice")

    def test_image_rule(self):
        self.release.show(self.train, self.release.image(size=(84, 56)))
        self.assertEqual(len(mm.load_verified(self.root, self.release.pin())["train"]), 2)
        two_frames = io.BytesIO()
        from PIL import Image
        Image.new("RGB", (28, 28), "red").save(two_frames, format="PNG", save_all=True,
                                               append_images=[Image.new("RGB", (28, 28), "blue")])
        bad_crc = raw_png(crc=1)
        for name, raw, pattern in (
                ("16-bit", raw_png(depth=16), "must be 8-bit RGB"),
                ("palette", png(mode="P", colour=3), "must be 8-bit RGB"),
                ("alpha", png(mode="RGBA", colour=(1, 2, 3, 4)), "must be 8-bit RGB"),
                ("grey", png(mode="L", colour=7), "must be 8-bit RGB"),
                ("grey with alpha", png(mode="LA", colour=(7, 9)), "must be 8-bit RGB"),
                ("transparent colour", raw_png(extra=chunk(b"tRNS", bytes(6))), "without transparency"),
                ("two frames", two_frames.getvalue(), "one still 8-bit RGB frame"),
                ("odd side", png(size=(30, 28)), "30 x 28; both sides must be multiples of 28"),
                ("too wide", png(size=(1568, 28)), "1568 x 28; both sides must be multiples of 28 and at most 1540"),
                ("400 megapixels", raw_png(width=20000, height=20000), "20000 x 20000"),
                ("bad checksum", bad_crc, "broken PNG"),
                ("truncated", png()[:-20], "broken PNG"),
                ("header only", png()[:30], "not a PNG file"),
                ("jpeg", b"\xff\xd8\xff\xe0" + bytes(64), "not a PNG file"),
                ("text", b"bad png", "not a PNG file")):
            with self.subTest(kind=name):
                self.train["images"] = [self.release.image(raw)]
                message = self.fails(pattern)
                self.assertTrue(message.startswith("train.jsonl line 1: "), message)
        self.assertEqual(mm.image_tokens(560, 364), 13 * 21)
        self.assertEqual(mm.image_tokens(1540, 1540), 3080)

    def test_image_ownership_per_split(self):
        shared = self.release.image()
        self.release.show(self.train, shared)
        self.release.show(self.splits["validation"][0], shared)
        self.fails("validation.jsonl line 1: its image is also used by another split")
        # The same pixels saved a second time are the same picture.
        again = self.release.image(png(compress_level=1))
        self.assertNotEqual(again, shared)
        self.splits["validation"][0]["images"] = [again]
        self.fails("validation.jsonl line 1: the same picture is stored a second time in another split")
        self.splits["validation"][0]["images"] = [self.release.image(colour="blue")]
        self.release.show(self.splits["train"][1], shared)
        pin = self.release.pin()
        mm.load_verified(self.root, pin)
        (self.root / shared).write_bytes(png(colour="green"))
        with self.assertRaisesRegex(ValueError, "train.jsonl line 1: SHA-256 mismatch"):
            mm.load_verified(self.root, pin)
        self.release.image()
        self.fails("its image is not listed in the manifest", **{"files__" + shared: None})
        pin = self.release.pin()
        media = self.root / "media"
        media.rename(self.root / "real")
        media.symlink_to(self.root / "real", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "train.jsonl line 1: Invalid or symlinked media path"):
            mm.load_verified(self.root, pin)

    def test_first_question_leaks_even_if_a_tool_history_differs(self):
        self.with_tool()
        self.splits["test"][0]["messages"][0] = copy.deepcopy(self.train["messages"][0])
        self.fails("test.jsonl line 1: the same question and images are in another split")

    def test_malformed_lines_name_the_file_and_line(self):
        good = json.dumps(self.splits["train"][1])
        pin = self.release.pin()
        manifest = json.loads((self.root / "manifest.json").read_text())
        deep = '{"id": ' + "[" * 100000 + "]" * 100000 + "}"
        for line, pattern in ((b"not json", "not valid JSON"), (b"", "not valid JSON"), (b"[1, 2]", "expected a JSON object"),
                              (b'{"id": "\xff"}', "not valid JSON"), (b'{"id": NaN}', "not valid JSON"),
                              (b'{"id": 1e999}', "not valid JSON"), (b'{"id": "a", "id": "b"}', "repeated JSON key"),
                              (deep.encode(), "not valid JSON"), (b"{}", "missing keys"),
                              (json.dumps(dict(self.train, messages=5)).encode(), "messages must be a non-empty list"),
                              (json.dumps(dict(self.train, messages=[5])).encode(), "message 1 must be a JSON object"),
                              (json.dumps(dict(self.train, tools=[5])).encode(), "tools must be a list"),
                              (json.dumps(dict(self.train, sources="x")).encode(), "sources must be a non-empty list"),
                              (json.dumps(dict(self.train, images={"a": 1})).encode(), "non-empty list")):
            with self.subTest(line=line[:30]):
                raw = good.encode() + b"\n" + line + b"\n"
                (self.root / "train.jsonl").write_bytes(raw)
                manifest["files"]["train.jsonl"] = sha(raw)
                text = json.dumps(manifest).encode()
                (self.root / "manifest.json").write_bytes(text)
                with self.assertRaisesRegex(mm.data.DataError, "^train.jsonl line 2: .*" + pattern) as caught:
                    mm.load_verified(self.root, sha(text))
                self.assertNotIn("\n", str(caught.exception))
                self.assertLess(len(str(caught.exception)), 400)
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(mm.main(["check", str(self.root), sha(text)]), 1)
                self.assertRegex(err.getvalue(), r"\Amultimodal.py: error: train.jsonl line 2: [^\n]*\n\Z")
        self.assertEqual(pin, self.release.pin())
        (self.root / "train.jsonl").write_bytes(b"")
        self.assertEqual(self.release.splits["train"], self.splits["train"])
        self.splits["train"] = []
        self.fails("train.jsonl: the manifest counts .* but the file holds")

    def test_unexpected_errors_are_located_too(self):
        pin = self.release.pin()
        with patch.object(mm, "_check_row", side_effect=TypeError("'NoneType' object is not iterable")):
            with self.assertRaisesRegex(mm.data.DataError, r"^train.jsonl line 1: malformed input \(TypeError: "):
                mm.load_verified(self.root, pin)

    def test_half_a_surrogate_pair_is_refused(self):
        # JSON may escape half of a pair. Such text cannot be stored as UTF-8 and no tokenizer gives it back.
        good = json.dumps(self.splits["train"][1])
        self.release.pin()
        manifest = json.loads((self.root / "manifest.json").read_text())

        def stored(line):
            """Write the row as the second line of train.jsonl. Returns the new pin."""
            raw = good.encode() + b"\n" + line + b"\n"
            (self.root / "train.jsonl").write_bytes(raw)
            manifest["files"]["train.jsonl"] = sha(raw)
            text = json.dumps(manifest).encode()
            (self.root / "manifest.json").write_bytes(text)
            return sha(text)

        for change in (lambda r: r["messages"][1].update(content="Bad \ud83d end."),
                       lambda r: r["messages"][0].update(content="Bad \ude00 end?"),
                       lambda r: r.update(id="id-\ud83d"), lambda r: r.update(concept="\udfff"),
                       lambda r: r.update(meta={"note": "\ud800"})):
            bad = copy.deepcopy(self.train)
            change(bad)
            pin = stored(json.dumps(bad).encode("ascii"))
            with self.assertRaisesRegex(mm.data.DataError, "^train.jsonl line 2: text with half of a surrogate pair") as caught:
                mm.load_verified(self.root, pin)
            self.assertNotIn("\n", str(caught.exception))
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(mm.main(["check", str(self.root), pin]), 1)
            self.assertRegex(err.getvalue(), r"\Amultimodal.py: error: train.jsonl line 2: [^\n]*surrogate[^\n]*\n\Z")
        # A whole pair, escaped or not, is one character.
        whole = copy.deepcopy(self.train)
        whole["messages"][1]["content"] = "Fine \U0001f600 end."
        for line in (json.dumps(whole).encode("ascii"), json.dumps(whole, ensure_ascii=False).encode("utf-8")):
            self.assertEqual(mm.load_verified(self.root, stored(line))["train"][1], whole)

    def test_tool_names_are_those_the_tokenizer_takes(self):
        self.with_tool()

        def rename(name):
            self.train["tools"][0]["function"]["name"] = name
            self.train["messages"][1]["tool_calls"][0]["function"]["name"] = name

        for name in ("read register", "fs.read", "a" * 65, "lire_\u00e9", "read/register"):
            with self.subTest(name=name):
                rename(name)
                self.assertIn("train.jsonl line 1: tool name ", self.fails("must be 1 to 64 letters, digits, underscores or dashes"))
        for name in ("a" * 64, "Read-Register_2", "7"):
            rename(name)
            self.assertEqual(mm.load_verified(self.root, self.release.pin())["train"][0], self.train)

    def test_marker_rule_in_tool_text(self):
        note = {"type": "function", "function": {"name": "note", "description": "Write a note.", "parameters": {
            "type": "object", "properties": {"text": {"type": "string"}}}}}
        self.train["tools"] = [note]
        self.train["messages"][1:1] = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call00001", "type": "function", "function": {
                "name": "note", "arguments": '{"text": "an <img> tag"}'}}]},
            {"role": "tool", "tool_call_id": "call00001", "content": "ok"}]
        self.assertEqual(mm.load_verified(self.root, self.release.pin())["train"][0], self.train)
        function = self.train["messages"][1]["tool_calls"][0]["function"]
        for arguments in ('{"text": "<image>\\nsee"}', '{"text": "\\u003cimage\\u003e"}'):
            function["arguments"] = arguments
            message = self.fails("may only stand at the start of the first user message")
            self.assertTrue(message.startswith("train.jsonl line 1: message 2: tool arguments hold the marker"), message)
        function["arguments"] = '{"text": "x"}'
        for change in (lambda: note["function"].update(description="Describe <image>."),
                       lambda: note["function"]["parameters"]["properties"]["text"].update(description="<image>")):
            saved = copy.deepcopy(note)
            change()
            message = self.fails("may only stand at the start of the first user message")
            self.assertTrue(message.startswith("train.jsonl line 1: a tool definition holds the marker"), message)
            note.clear()
            note.update(saved)
        self.assertEqual(mm.load_verified(self.root, self.release.pin())["train"][0], self.train)

    def test_image_data_for_every_row(self):
        def written(width, height, data, interlace=0, pieces=1):
            packed = zlib.compress(data)
            size = -(-len(packed) // pieces)
            parts = b"".join(chunk(b"IDAT", packed[i:i + size]) for i in range(0, len(packed), size))
            header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, interlace)
            return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + parts + chunk(b"IEND", b"")

        def interlaced(width, height):
            data = b""
            for x, y, dx, dy in mm.ADAM7:
                columns, rows = len(range(x, width, dx)), len(range(y, height, dy))
                data += (b"\x00" + bytes([200, 10, 30]) * columns) * rows
            return data

        line = b"\x00" + bytes([200, 10, 30]) * 28
        seven = interlaced(28, 56)
        self.assertEqual(len(seven), sum(len(range(y, 56, dy)) * (1 + 3 * len(range(x, 28, dx))) for x, y, dx, dy in mm.ADAM7))
        # The decoder shows rows that the file does not hold as black and reports nothing.
        for name, raw in (("one row of 28", written(28, 28, line)), ("27 rows of 28", written(28, 28, line * 27)),
                          ("last pass a row short", written(28, 56, seven[:-len(line)], interlace=1)),
                          ("without the last pass", written(28, 56, seven[:-28 * len(line)], interlace=1))):
            with self.subTest(kind=name):
                self.train["images"] = [self.release.image(raw)]
                self.train["messages"][0]["content"] = "<image>\nWhat holds the frame together?"
                message = self.fails("the PNG holds image data for fewer rows than its height")
                self.assertTrue(message.startswith("train.jsonl line 1: "), message)
        pictures = set()
        for raw in (written(28, 28, line * 28), written(28, 28, line * 28, pieces=5), written(28, 56, seven, interlace=1)):
            self.train["images"] = [self.release.image(raw)]
            self.assertEqual(len(mm.load_verified(self.root, self.release.pin())["train"]), 2)
            pictures.add(mm._check_png(raw, self.release.manifest["settings"]))
        self.assertEqual(len(pictures), 2)  # The same pixels in one chunk or five; the interlaced picture is taller.

    def test_as_chat_conditions(self):
        red, blue, green = (self.release.image(colour=colour) for colour in ("red", "blue", "green"))
        self.release.show(self.train, red, blue)
        self.train["messages"][1]["learn"] = True
        loaded = mm.load_verified(self.root, self.release.pin())["train"][0]
        original = copy.deepcopy(loaded)

        def sent(chat):
            return [base64.b64decode(part["image_url"]["url"].removeprefix("data:image/png;base64,"))
                    for part in chat["messages"][0]["content"] if part["type"] == "image_url"]

        full = mm.as_chat(loaded, self.root)
        self.assertEqual(full, mm.as_chat(loaded, self.root, images="full"))
        self.assertEqual(sent(full), [(self.root / red).read_bytes(), (self.root / blue).read_bytes()])
        self.assertEqual(full["messages"][0]["content"][-1], {"type": "text", "text": "What holds the frame together?"})
        none = mm.as_chat(loaded, self.root, images="none")
        self.assertEqual(none, {"messages": [{"role": "user", "content": "What holds the frame together?"},
                                             {"role": "assistant", "content": "Answer."}]})
        swapped = mm.as_chat(loaded, self.root, images=[green, red])
        self.assertEqual(sent(swapped), [(self.root / green).read_bytes(), (self.root / red).read_bytes()])
        self.assertEqual(swapped["messages"][0]["content"][-1], full["messages"][0]["content"][-1])
        self.assertEqual(swapped["messages"][1:], full["messages"][1:])
        self.assertEqual(loaded, original)
        for images, pattern in (([green], "match the row's image count"), ([green, red, blue], "image count"),
                                ("shuffled", '"full", "none" or a list'), ([green, "../x.png"], "Invalid or symlinked"),
                                ([green, "media/" + "0" * 64 + ".png"], "Missing or symlinked")):
            with self.assertRaisesRegex(mm.data.DataError, pattern):
                mm.as_chat(loaded, self.root, images=images)
        text = self.splits["train"][1]
        self.assertEqual(mm.as_chat(text, self.root, images=[]), mm.as_chat(text, self.root, images="none"))
        self.assertEqual(mm.as_chat(text, self.root), {"messages": text["messages"]})
        path = self.root / red
        path.write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            mm.as_chat(loaded, self.root)
        self.assertEqual(mm.as_chat(loaded, self.root, images="none"), none)
        path.unlink()
        path.symlink_to(self.root / blue)
        with self.assertRaisesRegex(ValueError, "symlinked"):
            mm.as_chat(loaded, self.root)

    def with_all_answer_types(self):
        """One held-out test row of each answer type, the first with a picture."""
        rows = [row(f"test-{kind}", f"Question for the answer type {kind}?") for kind in mm.ANSWER_TYPES]
        self.release.show(rows[0], self.release.image())
        self.splits["test"] = rows
        points = ["names the part", "gives the reason"]
        self.release.evals["test"] = answers = {
            "test-number": {"id": "test-number", "answer_type": "number", "key_points": points, "needs_image": True,
                            "image_facts": ["the scale"], "must_not": ["guesses"],
                            "numbers": [{"name": "depth", "value": 3.12, "tolerance": 0.05, "relative": False, "unit": "m"},
                                        {"name": "count", "value": 3, "tolerance": 0}]},
            "test-choice": {"id": "test-choice", "answer_type": "choice", "choice": "B", "key_points": points},
            "test-points": {"id": "test-points", "answer_type": "points", "key_points": points},
            "test-code": {"id": "test-code", "answer_type": "code", "entry_point": "step",
                          "hidden_tests": "assert step(1, 5) == 4\n", "key_points": points},
            "test-bytes": {"id": "test-bytes", "answer_type": "bytes", "bytes_hex": "01020306", "key_points": points},
            "test-abstain": {"id": "test-abstain", "answer_type": "abstain", "key_points": points,
                             "must_not": ["states a specific mass as fact"]}}
        return answers

    def test_eval_shape_and_ids(self):
        answers = self.with_all_answer_types()
        pin = self.release.pin()
        self.assertEqual(mm.load_eval(self.root, pin, "test"), answers)
        self.assertEqual(list(mm.load_eval(self.root, pin, "validation")), ["validation-1"])
        for split in ("train", "eval", None):
            with self.assertRaisesRegex(mm.data.DataError, "validation and test only"):
                mm.load_eval(self.root, pin, split)
        good = copy.deepcopy(answers)

        def refused(pattern):
            with self.assertRaisesRegex(mm.data.DataError, pattern) as caught:
                mm.load_eval(self.root, self.release.pin(), "test")
            self.assertNotIn("\n", str(caught.exception))
            answers.clear()
            answers.update(copy.deepcopy(good))

        for key, change, pattern in (
                ("test-number", {"numbers": None}, r"line 1: answer_type number needs \['numbers'\]"),
                ("test-number", {"numbers": []}, "numbers must be a non-empty list"),
                ("test-number", {"numbers": [{"name": "depth", "value": "3.12", "tolerance": 0.05}]}, "each number needs"),
                ("test-number", {"numbers": [{"name": "depth", "value": 3.12}]}, "each number needs"),
                ("test-number", {"numbers": [{"name": "depth", "value": 3.12, "tolerance": -1}]}, "each number needs"),
                ("test-number", {"numbers": [{"name": "depth", "value": True, "tolerance": 0}]}, "each number needs"),
                ("test-number", {"numbers": [{"name": "d", "value": 1, "tolerance": 0, "units": "m"}]}, "each number needs"),
                ("test-number", {"needs_image": None}, "a row with images needs needs_image"),
                ("test-number", {"image_facts": None}, "image_facts must list"),
                ("test-number", {"must_not": "guesses"}, "must_not must be a list"),
                ("test-choice", {"choice": None}, r"line 2: answer_type choice needs \['choice'\]"),
                ("test-choice", {"choice": "B or C"}, "choice must be one option letter"),
                ("test-choice", {"needs_image": False}, "only for rows with images"),
                ("test-choice", {"image_facts": ["x"]}, "only for rows with images"),
                ("test-points", {"key_points": None}, "line 3: key_points must be 2 to 8"),
                ("test-points", {"key_points": ["only one"]}, "key_points must be 2 to 8"),
                ("test-points", {"key_points": ["a", ""]}, "key_points must be 2 to 8"),
                ("test-points", {"key_points": ["a"] * 9}, "key_points must be 2 to 8"),
                ("test-points", {"answer_type": "essay"}, "answer_type must be one of"),
                ("test-points", {"answer_type": None}, "answer_type must be one of"),
                ("test-points", {"reference": "text"}, r"unknown keys \['reference'\]"),
                ("test-points", {"id": "test-code"}, "duplicate id"),
                ("test-points", {"id": "train-1"}, "its id is not a row of this split"),
                ("test-code", {"entry_point": None}, r"line 4: answer_type code needs \['entry_point'\]"),
                ("test-code", {"hidden_tests": None}, r"answer_type code needs \['hidden_tests'\]"),
                ("test-code", {"entry_point": "step()"}, "entry_point must name a function"),
                ("test-code", {"hidden_tests": " "}, "hidden_tests must be Python text"),
                ("test-code", {"hidden_tests": "Bearer " + "z" * 30}, "looks like it contains a bearer token"),
                ("test-bytes", {"bytes_hex": None}, r"line 5: answer_type bytes needs \['bytes_hex'\]"),
                ("test-bytes", {"bytes_hex": "0x01"}, "bytes_hex must be lower-case hex bytes"),
                ("test-bytes", {"bytes_hex": "0102030"}, "bytes_hex must be lower-case hex bytes"),
                ("test-bytes", {"bytes_hex": "01 02"}, "bytes_hex must be lower-case hex bytes"),
                ("test-abstain", {"must_not": None}, r"line 6: answer_type abstain needs \['must_not'\]"),
                ("test-abstain", {"must_not": []}, "must_not must be a list of claims")):
            with self.subTest(key=key, change=change):
                for name, value in change.items():
                    if value is None:
                        del answers[key][name]
                    else:
                        answers[key][name] = value
                refused("^eval/test.jsonl " + pattern if pattern.startswith("line") else pattern)
        del answers["test-bytes"]
        refused(r"eval/test.jsonl: no grading data for \['test-bytes'\]")
        answers["extra"] = dict(good["test-points"], id="extra")
        refused("eval/test.jsonl line 7: its id is not a row of this split")
        pin = self.release.pin()
        (self.root / "eval/test.jsonl").write_bytes(b"{}\n")
        with self.assertRaisesRegex(mm.data.DataError, "SHA-256 mismatch for test.jsonl"):
            mm.load_eval(self.root, pin, "test")
        (self.root / "eval").rename(self.root / "answers")
        (self.root / "eval").symlink_to(self.root / "answers", target_is_directory=True)
        with self.assertRaisesRegex(mm.data.DataError, "symlinked eval folder"):
            mm.load_eval(self.root, pin, "test")

    def test_training_loader_opens_only_its_split(self):
        self.with_all_answer_types()
        self.release.show(self.train, self.release.image(colour="blue"))
        pin = self.release.pin()
        opened = []
        read = mm._read

        def recording(path, digest):
            opened.append(path.relative_to(self.root).as_posix())
            return read(path, digest)

        with patch.object(mm, "_read", recording):
            rows = mm.load_rows("train", self.root, pin, "unused", ranks=4)
            self.assertEqual(opened, ["manifest.json", "train.jsonl", self.train["images"][0]])
            del opened[:]
            mm.load_verified(self.root, pin)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows.rows, self.splits["train"])
        self.assertEqual(rows.items, [(0, True), (1, True), (0, False), (0, False)])
        self.assertEqual(rows.pin, pin)
        self.assertFalse([name for name in opened if name.startswith("eval/")])
        self.assertEqual(sorted(name for name in opened if name.endswith(".jsonl")),
                         ["test.jsonl", "train.jsonl", "validation.jsonl"])
        for split in ("test", "eval/test", "all"):
            with self.assertRaisesRegex(ValueError, "cannot open the test split"):
                mm.load_rows(split, self.root, pin, "unused")
        # A training host needs neither the test rows nor the grading data.
        for name in ("test.jsonl", "eval/test.jsonl", "eval/validation.jsonl"):
            (self.root / name).unlink()
        self.assertEqual(len(mm.load_rows("validation", self.root, pin, "unused")), 1)
        for limit, pattern in ((8192, "at most the release's 4096"), (0, "must be positive"), ("4096", "must be positive")):
            with self.assertRaisesRegex(mm.data.DataError, pattern):
                mm.load_rows("train", self.root, pin, "unused", max_positions=limit)
        self.assertEqual(mm.load_rows("train", self.root, pin, "unused", max_positions=2048).max_positions, 2048)
        self.assertEqual(mm.load_rows("train", self.root, pin, "unused").max_positions, 4096)

    def test_check_command(self):
        self.with_all_answer_types()
        pin = self.release.pin()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(mm.main(["check", str(self.root), pin]), 0)
        reports = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["split"] for r in reports], ["train", "validation", "test"])
        self.assertEqual(reports[2]["answer_types"], dict.fromkeys(mm.ANSWER_TYPES, 1))
        self.assertEqual(reports[2]["images"], 1)
        # The command also reads the grading data, which the loaders never do.
        del self.release.evals["test"]["test-code"]["entry_point"]
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(mm.main(["check", str(self.root), self.release.pin()]), 1)
        self.assertRegex(err.getvalue(), r"\Amultimodal.py: error: eval/test.jsonl line 4: [^\n]*\n\Z")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(mm.main(["check", str(self.root / "absent"), pin]), 1)
            self.assertEqual(mm.main(["check", str(self.root), pin, "--expect-digest", "train=" + "0" * 64]), 1)
        self.assertEqual(len(err.getvalue().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
