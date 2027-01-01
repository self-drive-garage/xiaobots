"""Flash encoding, digests, batches, order and loss on CPU.

Tokenizer tests need FLASH_TEKKEN (the Flash tekken.json), tensor tests need PyTorch.
"""

import base64
import contextlib
import copy
import hashlib
import io
import json
import random
import tempfile
import unittest
import warnings
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from marine_fixture import SAMPLE, TEKKEN, TOOL, Release, call, mm, row, sample_pin

needs_tekken = unittest.skipUnless(TEKKEN, "Set FLASH_TEKKEN to the Flash tekken.json")
needs_torch = unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
# Encoding digest of fixed_rows() below. Produced with mistral-common 1.13.1 and tiktoken 0.14.0; any other
# pair of versions that encodes Flash chats the same way gives the same value.
FIXED_DIGEST = {True: "5925b277b96fe22bdcb62b130106f7a08130e86107cb7689a10dc958caa522bb", False: "e5b05f20a2388f504c4b7a58f8748b1d30a8708fa1656d060827a9224fa8f9f1"}
_tokenizer = None


def tokenizer():
    global _tokenizer
    if _tokenizer is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _tokenizer = mm.load_tokenizer(TEKKEN)
    return _tokenizer


def noise(width, height, seed=3):
    """A conforming picture with a different value in every pixel, as PNG bytes."""
    from PIL import Image

    pixels = random.Random(seed).randbytes(3 * width * height)
    buffer = io.BytesIO()
    Image.frombytes("RGB", (width, height), pixels).save(buffer, format="PNG")
    return buffer.getvalue()


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.release = Release(self.root)
        self.splits = self.release.splits
        self.train = self.splits["train"][0]

    def trace(self):
        """A system message, two pictures, a tool call and its result, a context-only turn and a second turn."""
        self.release.show(self.train, self.release.image(size=(56, 28)), self.release.image(size=(28, 84)))
        self.train["tools"] = [copy.deepcopy(TOOL)]
        self.train["messages"] = [
            {"role": "system", "content": "Answer briefly."}, self.train["messages"][0], call("call00001", 15),
            {"role": "tool", "tool_call_id": "call00001", "content": '{"value": 177}'},
            {"role": "assistant", "content": "It answers."},
            {"role": "user", "content": "And the next one?"},
            {"role": "assistant", "content": "Context only.", "learn": False},
            {"role": "user", "content": "Go on."}, {"role": "assistant", "content": "Done."}]
        return mm.load_verified(self.root, self.release.pin())["train"][0]

    def fixed_rows(self):
        """Rows whose text and picture sizes are fixed here, so that their encoding is a constant."""
        self.trace()
        self.splits["train"][1]["messages"][1]["content"] = "Register 0x0F, which reads 177 (0xB1) at 3.3 V \u00b1 5 %."
        self.splits["train"].append(row("train-3", "Summarise:\n\n```python\nx = [1, 2]\n```", "A list of two\nnumbers."))
        return self.release.pin()


@needs_tekken
class EncodingTest(Case):
    def test_versions_warn_and_the_file_is_pinned(self):
        with warnings.catch_warnings(record=True) as caught, \
                patch.object(mm, "versions", return_value=dict(mm.REFERENCE_VERSIONS)):
            warnings.simplefilter("always")
            mm.load_tokenizer(TEKKEN)
        self.assertEqual(caught, [])
        with patch.object(mm, "versions", return_value={"mistral-common": "1.13.1", "tiktoken": "0.14.0"}):
            with self.assertWarnsRegex(UserWarning, "differ from the reference .*encoding digests"):
                tok = mm.load_tokenizer(TEKKEN)
        sample = mm.encode(self.train, tok, self.root)
        self.assertEqual(sample["labels"][-1], tok.instruct_tokenizer.tokenizer.eos_id)
        self.assertEqual(set(mm.versions()), {"mistral-common", "tiktoken"})
        other = self.root / "tekken.json"
        other.write_bytes(Path(TEKKEN).read_bytes()[:-1])
        with self.assertRaisesRegex(mm.data.DataError, "SHA-256 mismatch for tekken.json"), \
                warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mm.load_tokenizer(other)
        self.assertEqual(hashlib.sha256(Path(TEKKEN).read_bytes()).hexdigest(), mm.TEKKEN_SHA256)
        self.assertEqual(tok.instruct_tokenizer.tokenizer.pad_id, mm.PAD)

    def test_rendering_masks_and_shift(self):
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        loaded = self.trace()
        tok = tokenizer()
        inst = tok.instruct_tokenizer
        image = inst.image_encoder.special_ids

        def text(tokens):
            return tok.decode(tokens, special_token_policy=SpecialTokenPolicy.KEEP)

        masked = mm.encode(loaded, tok, self.root, mask_thinking=True)
        plain = mm.encode(loaded, tok, self.root, mask_thinking=False)
        ids = masked["input_ids"] + masked["labels"][-1:]
        self.assertEqual(masked["input_ids"], plain["input_ids"])
        tools = json.dumps([TOOL], ensure_ascii=False)
        rendered = text([t for t in ids if t not in (image.img, image.img_break, image.img_end)])
        self.assertEqual(rendered, (
            '<s>[SYSTEM_PROMPT]Answer briefly.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]' + tools + '[/AVAILABLE_TOOLS]'
            '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]What holds the frame together?[/INST]'
            '[THINK][/THINK][TOOL_CALLS]read_register[ARGS]{"address": 15}</s>[TOOL_RESULTS]{"value": 177}'
            '[/TOOL_RESULTS][THINK][/THINK]It answers.</s>[INST]And the next one?[/INST][THINK][/THINK]Context only.'
            '</s>[INST]Go on.[/INST][THINK][/THINK]Done.</s>'))
        # Both pictures stand before the question, without the markers or their line breaks.
        start = ids.index(inst.BEGIN_INST) + 1
        grid = [image.img, image.img, image.img_end] + [image.img, image.img_break] * 2 + [image.img, image.img_end]
        self.assertEqual(ids[start:start + len(grid)], grid)
        self.assertEqual(len(grid), mm.image_tokens(56, 28) + mm.image_tokens(28, 84))
        self.assertEqual(text(ids[start + len(grid):ids.index(inst.END_INST)]), "What holds the frame together?")
        self.assertEqual([im.shape for im in masked["pixel_values"]], [(3, 28, 56), (3, 84, 28)])

        def learned(sample):
            return text([t for t in sample["labels"] if t != mm.IGNORE])

        self.assertEqual(learned(masked), '[TOOL_CALLS]read_register[ARGS]{"address": 15}</s>It answers.</s>Done.</s>')
        self.assertEqual(learned(plain), '[THINK][/THINK][TOOL_CALLS]read_register[ARGS]{"address": 15}</s>'
                                         '[THINK][/THINK]It answers.</s>[THINK][/THINK]Done.</s>')
        self.assertEqual(mm.supervised(plain) - mm.supervised(masked), 6)
        for sample in (masked, plain):
            labels = sample["labels"]
            self.assertEqual(len(labels), len(sample["input_ids"]))
            # Shifted once: the label of a position is the next input.
            self.assertTrue(all(y == mm.IGNORE or y == ids[i + 1] for i, y in enumerate(labels)))
            self.assertEqual(labels[-1], inst.tokenizer.eos_id)
            never = {inst.BEGIN_INST, inst.END_INST, inst.BEGIN_TOOL_RESULTS, inst.END_TOOL_RESULTS, inst.BEGIN_SYSTEM,
                     inst.END_SYSTEM, inst.BEGIN_AVAILABLE_TOOLS, inst.BEGIN_MODEL_SETTINGS, image.img,
                     image.img_break, image.img_end, inst.tokenizer.bos_id}
            self.assertFalse(never & set(labels))
            # labels[i] belongs to position i + 1: nothing up to the end of the first question is learned,
            # and nothing of a tool result, a later question or the context-only turn.
            for begin, end in ((inst.BOS, inst.END_INST), (inst.BEGIN_TOOL_RESULTS, inst.END_TOOL_RESULTS)):
                first, last = ids.index(begin), ids.index(end)
                self.assertEqual(set(labels[max(first - 1, 0):last]), {mm.IGNORE})
            second = ids.index(inst.BEGIN_INST, ids.index(inst.END_INST))
            third = ids.index(inst.BEGIN_INST, second + 1)
            self.assertEqual(set(labels[second - 1:ids.index(inst.END_INST, third)]), {mm.IGNORE})
        self.assertFalse({inst.BEGIN_THINK, inst.END_THINK} & set(masked["labels"]))
        self.assertEqual(plain["labels"].count(inst.BEGIN_THINK), 3)
        # Every turn is learned unless it says otherwise.
        del loaded["messages"][6]["learn"]
        self.assertIn("Context only.</s>", learned(mm.encode(loaded, tok, self.root, mask_thinking=True)))
        loaded["messages"][2]["learn"] = False
        self.assertNotIn(inst.TOOL_CALLS, mm.encode(loaded, tok, self.root)["labels"])
        # Without a picture the same text is encoded, and a text row carries no pixels.
        self.assertEqual(mm.encode(self.splits["test"][0], tok, self.root)["pixel_values"], [])

    def test_parallel_calls_and_reordered_results(self):
        loaded = self.trace()
        tok = tokenizer()
        inst = tok.instruct_tokenizer
        loaded["messages"][2]["tool_calls"].append(
            {"id": "call00002", "type": "function", "function": {"name": "read_register", "arguments": '{"address": 2}'}})
        loaded["messages"].insert(3, {"role": "tool", "tool_call_id": "call00002", "content": "Right"})
        mm._check_row(loaded, "train", self.release.manifest["settings"])
        sample = mm.encode(loaded, tok, self.root, mask_thinking=True)
        self.assertEqual(sample["labels"].count(inst.TOOL_CALLS), 2)
        self.assertEqual(sample["labels"].count(inst.tokenizer.eos_id), 3)
        self.assertNotIn(inst.BEGIN_TOOL_RESULTS, sample["labels"])
        self.assertNotIn(inst.END_TOOL_RESULTS, sample["labels"])

    def test_overlength_and_round_trip(self):
        tok = tokenizer()
        sample = mm.encode(self.train, tok, self.root)
        size = len(sample["input_ids"])
        self.assertEqual(mm.encode(self.train, tok, self.root, max_positions=size)["input_ids"], sample["input_ids"])
        with self.assertRaisesRegex(mm.data.DataError, f"train-1 needs {size} positions, limit is {size - 1}"):
            mm.encode(self.train, tok, self.root, max_positions=size - 1)
        ids = sample["input_ids"] + sample["labels"][-1:]
        self.assertEqual(mm._labels(self.train, ids, tok)[1:], sample["labels"])
        changed = copy.deepcopy(self.train)
        changed["messages"][-1]["content"] = "Answer"
        with self.assertRaisesRegex(mm.data.DataError, "Assistant round trip failed"):
            mm._labels(changed, ids, tok)
        changed["messages"][0]["content"] += " "
        with self.assertRaisesRegex(mm.data.DataError, "Input round trip failed"):
            mm._check_context(changed["messages"], ids, tok)
        # White space inside an answer is kept exactly as stored.
        self.train["messages"][-1]["content"] = "Line one.\n\n    indented\tend"
        kept = mm.encode(self.train, tok, self.root, mask_thinking=True)
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
        self.assertEqual(tok.decode([t for t in kept["labels"] if t != mm.IGNORE],
                                    special_token_policy=SpecialTokenPolicy.KEEP), "Line one.\n\n    indented\tend</s>")

    def test_no_resize(self):
        import cv2
        import numpy as np
        from mistral_common.protocol.instruct.chunk import ImageURLChunk
        from mistral_common.tokens.tokenizers.image import DATASET_MEAN, DATASET_STD, ImageEncoder, normalize
        from PIL import Image

        tok = tokenizer()
        raw = noise(84, 56)
        self.release.show(self.train, self.release.image(raw))
        loaded = mm.load_verified(self.root, self.release.pin())["train"][0]
        pixels, = mm.encode(loaded, tok, self.root)["pixel_values"]
        stored = np.array(Image.open(io.BytesIO(raw)), dtype=np.float32)
        self.assertEqual(stored.shape, (56, 84, 3))
        self.assertEqual((pixels.shape, pixels.dtype), ((3, 56, 84), np.float32))
        expected = (stored / 255 - np.array(DATASET_MEAN)) / np.array(DATASET_STD)
        self.assertTrue(np.allclose(pixels, expected.transpose(2, 0, 1), atol=1e-5))
        self.assertGreater(len(np.unique(pixels)), 200)
        # For a conforming image both resize kernels and the library's own encoder give these exact pixels,
        # so the result does not depend on the library version.
        for kernel in (cv2.INTER_AREA, cv2.INTER_CUBIC):
            resized = cv2.resize(stored, (84, 56), interpolation=kernel)
            self.assertTrue(np.array_equal(normalize(resized, DATASET_MEAN, DATASET_STD), pixels))
        encoder = tok.instruct_tokenizer.image_encoder
        url = ImageURLChunk(image_url="data:image/png;base64," + base64.b64encode(raw).decode())
        native = ImageEncoder(encoder.image_config, encoder.special_ids)(url)
        self.assertTrue(np.array_equal(native.image, pixels))
        self.assertEqual(native.tokens, encoder(url).tokens)
        # Anything that would need a resize or a conversion is refused, never resized.
        for size, mode in (((30, 28), "RGB"), ((28, 27), "RGB"), ((1568, 28), "RGB"), ((28, 28), "L"), ((28, 28), "RGBA")):
            buffer = io.BytesIO()
            Image.new(mode, size).save(buffer, format="PNG")
            bad = ImageURLChunk(image_url="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode())
            with self.assertRaisesRegex(mm.data.DataError, "Refusing to resize or convert"):
                encoder(bad)
            ImageEncoder(encoder.image_config, encoder.special_ids)(bad)  # The library would have resized it.
        unchecked = copy.deepcopy(loaded)
        unchecked["images"] = [self.release.image(size=(30, 28))]
        with self.assertRaisesRegex(mm.data.DataError, "Refusing to resize or convert"):
            mm.encode(unchecked, tok, self.root)
        with patch.object(mm, "_png_size", return_value=(84, 84)):
            with self.assertRaisesRegex(mm.data.DataError, r"train-1: pixels of shape \(3, 56, 84\) differ from the stored"):
                mm.encode(loaded, tok, self.root)

    def test_tool_call_turn_without_a_content_key(self):
        # The reader and the builder accept a turn that only calls tools without "content".
        tok = tokenizer()
        self.train["tools"] = [copy.deepcopy(TOOL)]
        self.train["messages"][1:1] = [call("call00001", 15), {"role": "tool", "tool_call_id": "call00001", "content": "177"}]
        with_text = mm.encode(mm.load_verified(self.root, self.release.pin())["train"][0], tok, self.root)
        for change in (lambda turn: turn.pop("content"), lambda turn: turn.update(content=None)):
            change(self.train["messages"][1])
            pin = self.release.pin()
            loaded = mm.load_verified(self.root, pin)["train"][0]
            self.assertFalse(loaded["messages"][1].get("content"))
            self.assertEqual(mm.encode(loaded, tok, self.root), with_text)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err, \
                    warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.assertEqual((mm.main(["check", str(self.root), pin, "--tekken", TEKKEN]), err.getvalue()), (0, ""))

    def test_every_encoding_error_names_the_row_in_one_line(self):
        tok = tokenizer()

        def refused(change, pattern):
            unchecked = copy.deepcopy(self.train)
            change(unchecked)
            with self.assertRaisesRegex(mm.data.DataError, pattern) as caught:
                mm.encode(unchecked, tok, self.root)
            self.assertNotIn("\n", str(caught.exception))

        # What the tokenizer library refuses is no traceback of the library.
        refused(lambda r: r.update(tools=[{"type": "function", "function": {"name": "fs.read", "parameters": {}}}]),
                r"^train-1: malformed input \(InvalidToolException: Function name was fs\.read ")
        refused(lambda r: r["messages"].pop(), r"^train-1: malformed input \(InvalidMessageStructureException: ")
        # Text that does not come back from the token ids, a missing picture and a row above the limit.
        refused(lambda r: r["messages"][1].update(content="Bad \ud83d end."), "^train-1: Assistant round trip failed$")
        refused(lambda r: r["messages"][0].update(content="Bad \ud83d end?"), "^train-1: Input round trip failed$")
        refused(lambda r: (r.update(images=["media/" + "0" * 64 + ".png"]), r["messages"][0].update(content="<image>\nWhat?")),
                "^train-1: Missing or symlinked 0{64}.png$")
        refused(lambda r: r["messages"][1].update(content="word " * 5000 + "end"), r"^train-1 needs \d+ positions, limit is 4096$")
        with patch.object(tok, "encode_chat_completion", side_effect=RuntimeError("first line\nsecond line")):
            refused(lambda r: None, r"^train-1: malformed input \(RuntimeError: first line second line\)$")
        # The check command prints the same line and no traceback.
        def check():
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err, \
                    warnings.catch_warnings():
                warnings.simplefilter("ignore")
                status = mm.main(["check", str(self.root), self.release.pin(), "--tekken", TEKKEN])
            return status, err.getvalue()

        with patch.object(mm, "_labels", side_effect=KeyError("content")):
            self.assertEqual(check(), (1, "multimodal.py: error: train-1: malformed input (KeyError: 'content')\n"))
        self.train["messages"][1]["content"] = "word " * 5000 + "end"
        status, err = check()
        self.assertEqual(status, 1)
        self.assertRegex(err, r"\Amultimodal.py: error: train-1 needs \d+ positions, limit is 4096\n\Z")

    def test_a_copied_dataset_loads_the_encoder_that_never_resizes(self):
        import pickle

        import numpy as np

        self.release.show(self.train, self.release.image(noise(56, 28)))
        rows = mm.load_rows("train", self.root, self.release.pin(), TEKKEN, ranks=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            first = rows[0]
            self.assertIsNotNone(rows.tokenizer)
            # A loader worker that is started as a new process receives a copy. The library's tokenizer
            # would arrive there rebuilt from its file, with the image encoder that resizes.
            for worker in (pickle.loads(pickle.dumps(rows)), copy.deepcopy(rows)):
                self.assertIsNone(worker.tokenizer)
                self.assertEqual((worker.rows, worker.items, worker.fingerprint()), (rows.rows, rows.items, rows.fingerprint()))
                again = worker[0]
                self.assertEqual(type(worker.tokenizer.instruct_tokenizer.image_encoder).__name__, "ExactEncoder")
                self.assertEqual((again["input_ids"], again["labels"]), (first["input_ids"], first["labels"]))
                self.assertTrue(np.array_equal(again["pixel_values"][0], first["pixel_values"][0]))
        self.assertIsNotNone(rows.tokenizer)  # The copy took nothing away from the original.

    @unittest.skipUnless(SAMPLE, "Set XIAOBOTS_SAMPLE_RELEASE to the sample release")
    def test_sample_release_encodes(self):
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        tok = tokenizer()
        inst = tok.instruct_tokenizer
        pin = sample_pin()
        manifest, splits = mm.load_manifest(SAMPLE, pin), mm.load_verified(SAMPLE, pin)
        settings = manifest["settings"]
        for rows in splits.values():
            for r in rows:
                sample = mm.encode(r, tok, SAMPLE, max_positions=settings["max_positions"],
                                   mask_thinking=settings["mask_thinking"])
                self.assertEqual([im.shape for im in sample["pixel_values"]], [(3, 364, 560)] * len(r.get("images", [])))
                self.assertEqual(sample["input_ids"].count(inst.image_encoder.special_ids.img_end), len(r.get("images", [])))
                answers = "".join((m.get("content") or "") + "".join(
                    f"[TOOL_CALLS]{c['function']['name']}[ARGS]{c['function']['arguments']}" for c in m.get("tool_calls", []))
                    + "</s>" for m in r["messages"] if m["role"] == "assistant")
                learned = tok.decode([t for t in sample["labels"] if t != mm.IGNORE],
                                     special_token_policy=SpecialTokenPolicy.KEEP)
                self.assertEqual(learned, answers)
                self.assertNotIn(inst.BEGIN_THINK, sample["labels"])
        by_id = {r["id"]: r for r in splits["train"]}
        system = mm.encode(by_id["sample-06"], tok, SAMPLE)
        self.assertEqual(tok.decode(system["input_ids"] + system["labels"][-1:], special_token_policy=SpecialTokenPolicy.KEEP), (
            '<s>[SYSTEM_PROMPT]Answer in one sentence.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "low"}'
            '[/MODEL_SETTINGS][INST]Why does a vehicle that is slightly buoyant need a vertical thruster to hold depth?'
            '[/INST][THINK][/THINK]Because the net upward force is constant, so only a steady downward thrust can '
            'balance it.</s>'))
        two = mm.encode(by_id["sample-03"], tok, SAMPLE)
        self.assertEqual(two["input_ids"].count(inst.image_encoder.special_ids.img), 2 * 13 * 20)
        self.assertEqual(len(two["input_ids"]) - len(mm.encode(by_id["sample-03"], tok, SAMPLE)["input_ids"]), 0)
        with contextlib.redirect_stdout(io.StringIO()) as out, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(mm.main(["check", SAMPLE, pin, "--tekken", TEKKEN, "--check-batches"]), 0)
        reports = {r["split"]: r for r in map(json.loads, out.getvalue().splitlines())}
        self.assertEqual({s: (r["rows"], r["images"], r["batches_checked"]) for s, r in reports.items()},
                         {"train": (6, 3, True), "validation": (3, 2, True), "test": (4, 1, True)})
        self.assertTrue(all(0 < r["supervised_tokens"] < r["longest"] * r["rows"] for r in reports.values()))
        self.assertTrue(all(len(r["encoding_sha256"]) == 64 for r in reports.values()))
        self.assertEqual(len({r["encoding_sha256"] for r in reports.values()}), 3)

    def test_encoding_digest(self):
        pin = self.fixed_rows()
        tok = tokenizer()
        rows = mm.load_verified(self.root, pin)["train"]
        for mask_thinking in (True, False):
            samples = [mm.encode(r, tok, self.root, mask_thinking=mask_thinking) for r in rows]
            digest = mm.encoding_digest((r["id"], s) for r, s in zip(rows, samples))
            # The definition, written out: one compact JSON line [id, input ids, labels] per row, in file order.
            plain = hashlib.sha256()
            for r, s in zip(rows, samples):
                plain.update((json.dumps([r["id"], s["input_ids"], s["labels"]]).replace(" ", "") + "\n").encode())
            self.assertEqual(digest, plain.hexdigest())
            self.assertEqual(digest, FIXED_DIGEST[mask_thinking])
            self.assertNotEqual(digest, mm.encoding_digest((r["id"], s) for r, s in zip(rows[::-1], samples[::-1])))
            self.assertNotEqual(digest, mm.encoding_digest((r["id"] + "x", s) for r, s in zip(rows, samples)))
            samples[0]["labels"][-1] += 1
            self.assertNotEqual(digest, mm.encoding_digest((r["id"], s) for r, s in zip(rows, samples)))

    def run_check(self, *arguments):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err, \
                warnings.catch_warnings():
            warnings.simplefilter("ignore")
            status = mm.main(["check", str(self.root), *arguments, "--tekken", TEKKEN])
        return status, [json.loads(line) for line in out.getvalue().splitlines()], err.getvalue()

    def test_digests_are_printed_written_and_compared(self):
        pin = self.fixed_rows()
        record = self.root.parent / (self.root.name + ".digests.json")
        self.addCleanup(lambda: record.unlink(missing_ok=True))
        status, reports, _ = self.run_check(pin, "--write-digests", str(record))
        self.assertEqual(status, 0)
        digests = {r["split"]: r["encoding_sha256"] for r in reports}
        self.assertEqual(digests["train"], FIXED_DIGEST[True])
        written = json.loads(record.read_text())
        self.assertEqual(written, {"manifest_sha256": pin, "tekken_sha256": mm.TEKKEN_SHA256, "mask_thinking": True,
                                   "versions": mm.versions(), "digests": digests})
        self.assertEqual(self.run_check(pin, "--digests", str(record))[0], 0)
        self.assertEqual(self.run_check(pin, "--expect-digest", "train=" + digests["train"],
                                        "--expect-digest", "test=" + digests["test"])[0], 0)
        status, _, err = self.run_check(pin, "--expect-digest", "validation=" + digests["train"])
        self.assertEqual(status, 1)
        self.assertRegex(err, r"\Amultimodal.py: error: Encoding digest mismatch for validation: [^\n]*--expect-digest[^\n]*\n\Z")
        status, _, err = self.run_check(pin, "--expect-digest", "holdout=" + digests["train"])
        self.assertEqual((status, "names a split that was not encoded" in err), (1, True))
        status, _, err = self.run_check(pin, "--write-digests", str(record))
        self.assertEqual((status, "File exists" in err, len(err.splitlines())), (1, True, 1))
        written["digests"]["validation"] = "0" * 64
        record.write_text(json.dumps(written))
        status, _, err = self.run_check(pin, "--digests", str(record))
        self.assertEqual(status, 1)
        self.assertIn(f"Encoding digest mismatch for validation: {digests['validation']} here, {'0' * 64} in", err)
        del written["digests"]["validation"]
        record.write_text(json.dumps(written))
        status, _, err = self.run_check(pin, "--digests", str(record))
        self.assertEqual((status, "holds no encoding digest for validation" in err), (1, True))
        # The file belongs to one release, one tokenizer file and one thinking mask.
        written["digests"] = digests
        for change in ({"manifest_sha256": "0" * 64}, {"tekken_sha256": "0" * 64}, {"mask_thinking": False}):
            record.write_text(json.dumps(dict(written, **change)))
            status, _, err = self.run_check(pin, "--digests", str(record))
            self.assertEqual((status, "was not written for this release" in err), (1, True))
        # Another thinking mask is another encoding of the same release.
        self.release.manifest["settings"]["mask_thinking"] = False
        status, reports, _ = self.run_check(self.release.pin())
        self.assertEqual((status, reports[0]["encoding_sha256"]), (0, FIXED_DIGEST[False]))
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(mm.main(["check", str(self.root), self.release.pin(), "--digests", str(record)]), 1)
        self.assertIn("Encoding digests need --tekken", err.getvalue())

    def test_length_order_dataset(self):
        answers = ["Short.", "A longer answer of several words that takes more positions.", "Mid length answer here.",
                   "Tiny.", "The longest of them all: " + "one more clause, " * 12 + "and the end."]
        self.splits["train"] = [row(f"train-{i}", f"Question number {i} about part {i}?", answer)
                                for i, answer in enumerate(answers)]
        self.release.show(self.splits["train"][3], self.release.image(size=(56, 56)))
        pin = self.release.pin()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stored = mm.load_rows("train", self.root, pin, TEKKEN, ranks=2)
            rows = mm.load_rows("train", self.root, pin, TEKKEN, ranks=2, order="length", global_batch_size=2, seed=5)
            again = mm.load_rows("train", self.root, pin, TEKKEN, ranks=2, order="length", global_batch_size=2, seed=5)
            with self.assertRaisesRegex(mm.data.DataError, "multiple of the number of ranks"):
                mm.load_rows("train", self.root, pin, TEKKEN, ranks=2, order="length", global_batch_size=3)
            with self.assertRaisesRegex(mm.data.DataError, 'order must be "file" or "length"'):
                mm.load_rows("train", self.root, pin, TEKKEN, order="random")
            # A row over the limit stops the factory, before any update, and is named with its length.
            longest = max(rows.lengths)
            with self.assertRaisesRegex(mm.data.DataError, f"train-4 needs {longest} positions, limit is {longest - 1}"):
                mm.load_rows("train", self.root, pin, TEKKEN, order="length", max_positions=longest - 1)
            lengths = [len(stored[i]["input_ids"]) for i in range(5)]
            self.assertEqual(rows.lengths, lengths)
            self.assertEqual(stored.items, [(0, True), (1, True), (2, True), (3, True), (4, True), (0, False)])
            self.assertEqual((len(rows), rows.items, rows.block_positions), (6, again.items, again.block_positions))
            # The fingerprint is what the ranks of a run compare: same release, order, limit and rank count.
            other = mm.load_rows("train", self.root, pin, TEKKEN, ranks=1, order="length", global_batch_size=2, seed=5)
            lower = mm.load_rows("train", self.root, pin, TEKKEN, ranks=2, max_positions=2048)
            marks = [data.fingerprint() for data in (rows, again, stored, other, lower)]
            self.assertEqual(marks[0], marks[1])
            self.assertEqual(len(set(marks)), 4)
            self.assertRegex(marks[0], r"\A[0-9a-f]{64}\Z")
            # Every row once, the longest block first, the short block of the shortest row last with a masked copy.
            by_length = sorted(range(5), key=lambda i: -lengths[i])
            self.assertEqual(sorted(i for i, real in rows.items if real), [0, 1, 2, 3, 4])
            self.assertEqual([i for i, _ in rows.items[:2]], by_length[:2])
            self.assertEqual(rows.items[4:], [(by_length[4], True), (by_length[4], False)])
            self.assertEqual(rows.block_positions, [lengths[rows.items[i - i % 2][0]] for i in range(6)])
            samples = [rows[i] for i in range(6)]
            self.assertEqual([len(s["input_ids"]) for s in samples], [lengths[i] for i, _ in rows.items])
            self.assertEqual(set(samples[5]["labels"]), {mm.IGNORE})
            self.assertEqual(samples[5]["input_ids"], samples[4]["input_ids"])
            self.assertEqual([s["track"] for s in samples], [mm.TRACKS.index("debugging")] * 6)
            self.assertEqual(set(stored[5]["labels"]), {mm.IGNORE})
            self.assertNotIn("block_positions", stored[0])
            with self.assertRaises(IndexError):
                rows[6]
        # An update lasts as long as its longest row on any rank: count every rank at that length.
        def cost(dataset):
            return mm.padded_positions(lengths, [[i for i, _ in dataset.items[k:k + 2]] for k in (0, 2, 4)])

        self.assertEqual(cost(stored) - cost(rows), 2 * (lengths[1] - lengths[0]))
        self.assertGreater(lengths[1], lengths[0])
        self.assertEqual(cost(rows), sum(rows.block_positions))
        if find_spec("torch"):
            from torch.utils.data import DistributedSampler

            ranks = [list(DistributedSampler(rows, num_replicas=2, rank=rank, shuffle=False)) for rank in range(2)]
            for update in range(3):
                batches = [mm.collate([samples[ranks[rank][update]]], pad_to="block") for rank in range(2)]
                # The rows of one update are one block and have one shape on every rank.
                self.assertEqual(sorted(ranks[rank][update] for rank in range(2)), [2 * update, 2 * update + 1])
                self.assertEqual({tuple(b["input_ids"].shape) for b in batches}, {(1, rows.block_positions[2 * update])})
            with self.assertRaisesRegex(mm.data.DataError, 'needs a dataset built with order "length"'):
                mm.collate([stored[0]], pad_to="block")


class OrderTest(unittest.TestCase):
    def test_blocks_of_similar_length_are_reproducible(self):
        lengths = [random.Random(i).randint(60, 2400) for i in range(326)]
        blocks = mm.length_blocks(lengths, 16, seed=1234)
        self.assertEqual(blocks, mm.length_blocks(lengths, 16, seed=1234))
        self.assertEqual(sorted(i for block in blocks for i in block), list(range(326)))
        self.assertEqual([len(block) for block in blocks], [16] * 20 + [6])
        # The longest rows form the first update, the shortest rows the short last one.
        by_length = sorted(range(326), key=lambda i: (-lengths[i], i))
        self.assertEqual((blocks[0], blocks[-1]), (by_length[:16], by_length[320:]))
        other = mm.length_blocks(lengths, 16, seed=1235)
        self.assertNotEqual(other, blocks)
        self.assertEqual(sorted(map(tuple, other)), sorted(map(tuple, blocks)))
        self.assertNotEqual(blocks[1:-1], sorted(blocks[1:-1], key=lambda block: -lengths[block[0]]))
        for block in blocks:
            longest, shortest = max(lengths[i] for i in block), min(lengths[i] for i in block)
            self.assertLess(longest - shortest, 200)
        real = sum(lengths)
        stored = [list(range(start, min(start + 16, 326))) for start in range(0, 326, 16)]
        in_file_order = mm.padded_positions(lengths, stored) - real
        in_length_order = mm.padded_positions(lengths, blocks) - real
        static = 326 * 4096 - real
        # Padding as a share of the real positions: static 4,096, file order, length order.
        self.assertGreater(static / real, 2.0)
        self.assertGreater(in_file_order / real, 0.5)
        self.assertLess(in_length_order / real, 0.05)
        self.assertEqual(mm.length_blocks([5, 9, 7], 16, 0), [[1, 2, 0]])
        self.assertEqual(mm.length_blocks([], 16, 0), [])

    @needs_tekken
    @unittest.skipUnless(SAMPLE, "Set XIAOBOTS_SAMPLE_RELEASE to the sample release")
    def test_padding_saved_on_the_sample_release(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows = mm.load_rows("train", SAMPLE, sample_pin(), TEKKEN, ranks=2, order="length", global_batch_size=2)
        lengths = rows.lengths
        self.assertEqual(len(lengths), 6)
        stored = [[0, 1], [2, 3], [4, 5]]
        ordered = [[i for i, _ in rows.items[k:k + 2]] for k in (0, 2, 4)]
        real = sum(lengths)
        in_file_order = mm.padded_positions(lengths, stored) - real
        in_length_order = mm.padded_positions(lengths, ordered) - real
        self.assertEqual(sum(rows.block_positions) - real, in_length_order)
        self.assertLess(in_length_order, in_file_order / 1.5)
        self.assertGreater(6 * 4096 - real, 10 * in_file_order)


@needs_torch
class BatchTest(unittest.TestCase):
    def samples(self):
        import torch

        one, two = torch.ones(3, 28, 56), torch.ones(3, 56, 28) * 2
        return [{"input_ids": [1, 1], "labels": [-100, 1], "pixel_values": [], "track": 0, "block_positions": 4},
                {"input_ids": [1, 2, 1], "labels": [-100, 0, 1], "pixel_values": [one, two], "track": 2,
                 "block_positions": 4}]

    def test_padding_choices(self):
        samples = self.samples()
        batch = mm.collate(samples)
        self.assertEqual(set(batch), {"input_ids", "attention_mask", "labels", "pixel_values", "image_sizes"})
        self.assertEqual(batch["input_ids"].tolist(), [[1, 1, mm.PAD], [1, 2, 1]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 0], [1, 1, 1]])
        self.assertEqual(batch["labels"].tolist(), [[-100, 1, -100], [-100, 0, 1]])
        for options, width in (({"pad_to": 7}, 7), ({"pad_to": 3}, 3), ({"pad_to": "block"}, 4),
                               ({"pad_multiple": 4}, 4), ({"pad_multiple": 3}, 3), ({"pad_multiple": 2}, 4),
                               ({"pad_multiple": 1}, 3), ({"pad_to": None, "pad_multiple": None}, 3)):
            padded = mm.collate(samples, **options)
            self.assertEqual(tuple(padded["input_ids"].shape), (2, width), options)
            self.assertEqual(padded["attention_mask"].sum().item(), 5)
            self.assertEqual(padded["labels"][:, :3].tolist(), batch["labels"].tolist())
            self.assertTrue((padded["labels"][:, 3:] == -100).all() and (padded["input_ids"][:, 3:] == mm.PAD).all())
        for options, pattern in (({"pad_to": 2}, "Refusing to truncate"), ({"pad_to": 8, "pad_multiple": 4}, "not both"),
                                 ({"pad_to": "longest"}, 'a number of positions or "block"'), ({"pad_to": 4.0}, "a number"),
                                 ({"pad_multiple": 0}, "positive whole number"), ({"pad_multiple": "8"}, "positive")):
            with self.assertRaisesRegex(mm.data.DataError, pattern):
                mm.collate(samples, **options)
        samples[1]["block_positions"] = 2
        samples[0]["block_positions"] = 2
        with self.assertRaisesRegex(mm.data.DataError, "Refusing to truncate"):
            mm.collate(samples, pad_to="block")
        samples[0]["labels"] = [-100]
        with self.assertRaisesRegex(mm.data.DataError, "Unaligned targets"):
            mm.collate(samples)
        with self.assertRaisesRegex(mm.data.DataError, "Empty batch"):
            mm.collate([])

    def test_pixels_sizes_and_tracks(self):
        samples = self.samples()
        text = mm.collate(samples[:1], pad_to=4096)
        self.assertEqual(set(text), {"input_ids", "attention_mask", "labels"})
        self.assertEqual(tuple(text["input_ids"].shape), (1, 4096))
        batch = mm.collate(samples, tracks=True)
        self.assertEqual(batch["track"].tolist(), [0, 2])
        self.assertEqual(batch["image_sizes"].tolist(), [[28, 56], [56, 28]])
        self.assertEqual(tuple(batch["pixel_values"].shape), (2, 3, 56, 56))
        self.assertTrue((batch["pixel_values"][0, :, :28] == 1).all() and (batch["pixel_values"][1, :, :, :28] == 2).all())
        self.assertFalse(batch["pixel_values"][0, :, 28:].any())
        self.assertFalse(batch["pixel_values"][1, :, :, 28:].any())

    def test_forward_gets_the_images_and_no_targets(self):
        import torch

        batch = mm.collate(self.samples(), tracks=True)

        def stub(input_ids, attention_mask, pixel_values, image_sizes):
            self.assertEqual(image_sizes.tolist(), [[28, 56], [56, 28]])
            logits = torch.zeros((*input_ids.shape, 2))
            logits[1, 1, 0] = pixel_values[0, 0, 0, 0]
            return SimpleNamespace(logits=logits)

        result = mm.forward_loss(stub, batch)
        sums, counts = mm.forward_parts(stub, batch)
        self.assertEqual(counts.tolist(), [1, 2])
        self.assertTrue(torch.allclose(result, (sums / counts).mean()))
        batch["pixel_values"].zero_()
        self.assertLess(result, mm.forward_loss(stub, batch))

        class Model(torch.nn.Module):
            def forward(self, input_ids, pixel_values=None, **extra):
                self.seen = sorted(extra)
                return torch.zeros((*input_ids.shape, 2))

        model = Model()
        mm.forward_loss(model, batch)
        self.assertEqual(model.seen, ["attention_mask", "image_sizes"])
        text = mm.collate(self.samples()[:1])
        self.assertTrue(torch.allclose(mm.forward_loss(lambda input_ids: torch.zeros(1, 2, 2), text), torch.tensor(0.6931472)))

    def test_validation_cannot_silently_drop_images_or_sizes(self):
        batch = mm.collate(self.samples(), tracks=True)
        for model in (lambda input_ids: None, lambda input_ids, pixel_values: None):
            with self.assertRaisesRegex(mm.data.DataError, "cannot accept required image inputs.*image_sizes"):
                mm.forward_parts(model, batch)


def reference(logits, labels):
    """Plain loops over rows and positions: conversation mean, token mean and the supervised tokens per row."""
    import torch

    logp = torch.log_softmax(logits.double(), dim=-1)
    rows = [[-logp[b, t, labels[b, t]].item() for t in range(labels.shape[1]) if labels[b, t] != -100]
            for b in range(labels.shape[0])]
    real = [losses for losses in rows if losses]
    conversation = sum(sum(losses) / len(losses) for losses in real) / len(real) if real else None
    token = sum(map(sum, real)) / sum(map(len, real)) if real else None
    return conversation, token, [len(losses) for losses in rows]


@needs_torch
class LossTest(unittest.TestCase):
    def batch(self, rows=6, positions=40, vocabulary=50, seed=0):
        """Rows of mixed length; row 2 has no supervised token."""
        import torch

        generator = torch.Generator().manual_seed(seed)
        logits = torch.randn(rows, positions, vocabulary, generator=generator) * 3
        labels = torch.randint(0, vocabulary, (rows, positions), generator=generator)
        for row_index in range(rows):
            start, end = 3 + row_index, positions - 5 * row_index
            labels[row_index, :start] = -100
            labels[row_index, end:] = -100
        labels[2] = -100
        labels[4, 12:15] = -100
        return logits, labels

    def test_matches_a_plain_reference(self):
        import torch

        logits, labels = self.batch()
        conversation, token, counts = reference(logits, labels)
        sums, found = mm.loss_parts(logits, labels)
        self.assertEqual(found.tolist(), counts)
        self.assertEqual(counts[2], 0)
        self.assertEqual(len(set(counts)), 6)
        self.assertAlmostEqual(mm.conversation_loss(logits, labels).item(), conversation, places=5)
        self.assertAlmostEqual((sums.sum() / found.sum()).item(), token, places=5)
        self.assertNotAlmostEqual(conversation, token, places=3)
        self.assertEqual(sums[2].item(), 0)
        self.assertEqual(mm.row_count(labels), 5)
        # Ranks that each hold one row add up to the whole update when they share its row count.
        parts = [mm.conversation_loss(x, y, denominator=5) for x, y in zip(logits.split(1), labels.split(1))]
        self.assertAlmostEqual(sum(parts).item(), conversation, places=5)
        self.assertEqual(parts[2].item(), 0)
        with self.assertRaisesRegex(ValueError, "No real conversations"):
            mm.conversation_loss(logits[2:3], labels[2:3])
        with self.assertRaisesRegex(ValueError, "Incompatible logits and labels"):
            mm.conversation_loss(logits[:, :-1], labels)
        # The earlier full-size computation gives the same number.
        from torch.nn.functional import cross_entropy
        old = cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=-100, reduction="none")
        old = (old.view_as(labels).sum(dim=1) / found.clamp_min(1)).sum() / 5
        self.assertTrue(torch.allclose(mm.conversation_loss(logits, labels), old, atol=1e-6))

    def test_only_supervised_positions_are_cast(self):
        import torch
        from torch.nn import functional

        logits, labels = self.batch()
        half = logits.to(torch.bfloat16)
        supervised = int((labels != -100).sum())
        seen, casts = [], []
        real_cross_entropy, real_float = functional.cross_entropy, torch.Tensor.float

        def cross_entropy(inputs, *args, **kwargs):
            seen.append((tuple(inputs.shape), inputs.dtype))
            return real_cross_entropy(inputs, *args, **kwargs)

        def cast(tensor):
            casts.append(tuple(tensor.shape))
            return real_float(tensor)

        with patch.object(functional, "cross_entropy", cross_entropy), patch.object(torch.Tensor, "float", cast):
            loss = mm.conversation_loss(half, labels)
        self.assertEqual(seen, [((supervised, 50), torch.float32)])
        self.assertEqual(casts, [(supervised, 50)])
        self.assertLess(supervised, labels.numel() / 2)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertAlmostEqual(loss.item(), reference(half.float(), labels)[0], places=4)

    def test_gradients_and_padding_only_batches(self):
        import torch

        logits, labels = self.batch()
        logits.requires_grad_(True)
        mm.conversation_loss(logits, labels).backward()
        touched = logits.grad.abs().sum(dim=-1) > 0
        self.assertEqual(touched.tolist(), (labels != -100).tolist())
        # A rank that holds only masked padding still returns a loss it can back-propagate: zero.
        empty = torch.randn(2, 5, 7, requires_grad=True)
        loss = mm.conversation_loss(empty, torch.full((2, 5), -100), denominator=16)
        loss.backward()
        self.assertEqual((loss.item(), empty.grad.abs().sum().item()), (0.0, 0.0))

    def test_validation_totals_per_track(self):
        import torch

        logits, labels = self.batch(rows=8, positions=60, seed=3)
        track = torch.tensor([0, 1, 2, 0, 0, 2, 2, 0])
        self.assertEqual(int((labels[2] != -100).sum()), 0)
        whole = mm.track_totals(*mm.loss_parts(logits, labels), track)
        # Two ranks, or two batches, add up to the same totals.
        halves = sum(mm.track_totals(*mm.loss_parts(logits[part], labels[part]), track[part])
                     for part in (slice(0, 3), slice(3, 8)))
        self.assertTrue(torch.allclose(whole, halves))
        self.assertEqual((whole.dtype, tuple(whole.shape)), (torch.float64, (3, 4)))
        metrics = mm.validation_metrics(whole)
        conversation, token, counts = reference(logits, labels)
        self.assertAlmostEqual(metrics["val_loss"], conversation, places=5)
        self.assertAlmostEqual(metrics["val_loss_token"], token, places=5)
        self.assertEqual((metrics["conversations"], metrics["num_label_tokens"]), (7, sum(counts)))
        for index, name in enumerate(mm.TRACKS):
            rows = track == index
            conversation, token, counts = reference(logits[rows], labels[rows])
            self.assertEqual(metrics[f"conversations_{name}"], sum(1 for count in counts if count))
            self.assertEqual(metrics[f"num_label_tokens_{name}"], sum(counts))
            self.assertAlmostEqual(metrics[f"val_loss_{name}"], conversation, places=5)
            self.assertAlmostEqual(metrics[f"val_loss_token_{name}"], token, places=5)
        # Row 2 is the only debugging row among the first three and is padding: counts only, no loss.
        first = mm.validation_metrics(mm.track_totals(*mm.loss_parts(logits[:3], labels[:3]), track[:3]))
        self.assertEqual((first["conversations_debugging"], first["num_label_tokens_debugging"]), (0, 0))
        self.assertNotIn("val_loss_debugging", first)
        self.assertEqual(first["conversations"], 2)
        self.assertEqual(len(metrics), 16)


if __name__ == "__main__":
    unittest.main()
