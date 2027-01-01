"""The image benchmark on small releases and fake model clients. No network, credentials or model weights.

The tests read releases through the shared reader of sft/multimodal.py once that file offers the
contract, and through a stand-in with the same four names until then. The first line of the test
output says which one was used.
"""

import base64
import contextlib
import csv
import fcntl
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import bench
import vision
from vision_fixtures import (STAND_IN, Judge, Table, media, missing_package, png, sample_release,
                             shared_reader, standard)

KIND, READER, WHY = shared_reader()
SAMPLE = sample_release()


def setUpModule():
    print(f"\ntest_vision: release reader in use: {KIND}" + (f" ({WHY})" if WHY else ""), file=sys.stderr)
    if KIND == "stand-in":
        patcher = patch.object(vision, "reader", lambda: READER)
        patcher.start()
        unittest.addModuleCleanup(patcher.stop)


def seeing(suite):
    """Answers with the reference when it gets the row's own pictures, and declines otherwise."""
    table = {}
    for rows in suite["rows"].values():
        for item in rows:
            table[vision.question(item), tuple(item.get("images", []))] = vision.reference(item)
            table.setdefault(vision.question(item), "I cannot tell without the right picture.")
    return table


def blind_to_pictures(suite):
    """Answers with the reference whatever it is shown."""
    return {vision.question(item): vision.reference(item) for rows in suite["rows"].values() for item in rows}


def tree(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def run_main(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        vision.main(list(argv))
    return out.getvalue()


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class Release(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.root = self.tmp / "release"
        self.pin, self.splits, self.evals = standard(self.root)
        self.suite = vision.load(self.root, self.pin)
        self.run = self.tmp / "runs" / "trial"
        self.folder = self.run / "test"

    def variant(self, change=None, settings=None):
        root = self.tmp / f"variant-{len(list(self.tmp.iterdir()))}"
        pin, _, _ = standard(root, settings, change)
        return root, pin

    def collect(self, client, label, **options):
        return quiet(vision.collect, client, self.folder / "answers" / label, self.suite, "test", **options)

    def records(self, label):
        return {str(p.relative_to(self.folder / "answers" / label)): vision.read(p)
                for p in sorted((self.folder / "answers" / label).glob("*/*.json"))}


class LoadingTest(Release):
    def test_training_data_and_its_images_need_not_be_present(self):
        (self.root / "train.jsonl").unlink()
        (self.root / self.splits["train"][1]["images"][0]).unlink()
        self.assertEqual(vision.load(self.root, self.pin), self.suite)

    def test_a_symlinked_release_is_refused(self):
        link = self.tmp / "linked-release"
        link.symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, "unsafe release"):
            vision.load(link, self.pin)

    def test_held_out_splits_and_grading_data_only(self):
        self.assertEqual(set(self.suite["rows"]), {"validation", "test"})
        self.assertEqual([r["id"] for r in self.suite["rows"]["test"]],
                         ["t-depth", "t-depth-sea", "t-curve", "t-pair", "t-frame", "t-mass", "t-loss", "t-step"])
        self.assertEqual(set(self.suite["eval"]["test"]), {r["id"] for r in self.suite["rows"]["test"]})
        self.assertEqual(self.suite["eval"]["test"]["t-frame"]["bytes_hex"], "01020306")
        self.assertNotIn("train-1", json.dumps(self.suite, default=str))
        self.assertEqual(self.suite["settings"]["max_images_per_row"], 2)

    def test_a_wrong_pin_is_refused(self):
        with self.assertRaises(ValueError):
            vision.load(self.root, "0" * 64)

    def test_a_release_inside_the_checkout_is_refused(self):
        with patch.object(vision, "REPO", self.tmp), self.assertRaisesRegex(ValueError, "outside the checkout"):
            vision.load(self.root, self.pin)
        with patch.object(vision, "REPO", self.tmp), self.assertRaises(ValueError):
            vision.main(["check", "--dataset", str(self.root), "--sha256", self.pin])

    def test_a_system_message_is_accepted_and_sent_first(self):
        item = next(r for r in self.suite["rows"]["test"] if r["id"] == "t-loss")
        messages, images = vision.build(self.suite, item, "full", {})
        self.assertEqual(messages, [{"role": "system", "content": "Answer in two sentences."},
                                    {"role": "user", "content": vision.question(item)}])
        self.assertEqual(images, [])

    def test_held_out_rows_keep_one_question_and_no_tools(self):
        def more_turns(splits, evals, pictures):
            splits["test"][4]["messages"] += [{"role": "user", "content": "And in decimal?"},
                                             {"role": "assistant", "content": "1 2 3 6."}]

        def tools(splits, evals, pictures):
            splits["test"][4]["tools"] = [{"type": "function", "function": {
                "name": "read", "description": "Read a register",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}]

        for change in (more_turns, tools):
            root, pin = self.variant(change)
            with self.assertRaisesRegex(ValueError, "t-frame|line 5"):
                vision.load(root, pin)

    def test_more_images_than_the_manifest_allows(self):
        root, pin = self.variant(settings={"max_images_per_row": 1})
        with self.assertRaisesRegex(ValueError, "t-pair|line 4"):
            vision.load(root, pin)

    def test_grading_data_must_match_the_rows(self):
        def missing(splits, evals, pictures):
            evals["test"]["t-frame"].pop("bytes_hex")

        def unknown(splits, evals, pictures):
            evals["test"]["t-frame"]["answer_type"] = "essay"

        for change in (missing, unknown):
            root, pin = self.variant(change)
            with self.assertRaises(ValueError):
                vision.load(root, pin)


class ConditionTest(Release):
    def setUp(self):
        super().setUp()
        self.rows = {r["id"]: r for r in self.suite["rows"]["test"]}
        self.plan = vision.shuffle_plan(self.suite["rows"]["test"], vision.SEED)

    def test_which_rows_get_which_conditions(self):
        work, plan = vision.tasks(self.suite, "test", vision.SEED)
        got = {}
        for item, condition in work:
            got.setdefault(item["id"], []).append(condition)
        for uid, conditions in got.items():
            self.assertEqual(conditions, ["full", "no_image", "shuffled"] if self.rows[uid].get("images") else ["full"])
        self.assertEqual(len(work), 4 * 3 + 4)
        # The only picture of the validation split has no partner, so that row is not shuffled.
        self.assertEqual([c for _, c in vision.tasks(self.suite, "validation", vision.SEED)[0]],
                         ["full", "no_image", "full"])

    def test_the_three_requests_of_one_row(self):
        item = self.rows["t-pair"]
        text = "The first frame is darker than the second. What changed between them?"
        full, full_images = vision.build(self.suite, item, "full", self.plan)
        none, none_images = vision.build(self.suite, item, "no_image", self.plan)
        other, other_images = vision.build(self.suite, item, "shuffled", self.plan)
        self.assertEqual(full_images, item["images"])
        self.assertEqual([p["type"] for p in full[0]["content"]], ["image_url", "image_url", "text"])
        self.assertEqual(full[0]["content"][-1], {"type": "text", "text": text})
        # Without pictures the same text is sent as a plain string, as for a text row.
        self.assertEqual((none, none_images), ([{"role": "user", "content": text}], []))
        self.assertEqual(other[0]["content"][-1], full[0]["content"][-1])
        self.assertEqual(len(other_images), 2)
        self.assertFalse(set(other_images) & set(item["images"]))
        self.assertEqual(other_images, self.plan["t-pair"])
        for messages in (full, none, other):
            self.assertNotIn("<image>", json.dumps(messages))
            self.assertEqual(len(messages), 1)
        with self.assertRaisesRegex(ValueError, "no no_image condition"):
            vision.build(self.suite, self.rows["t-frame"], "no_image", self.plan)

    def test_shuffled_pictures_come_from_other_rows_and_other_groups(self):
        owner = {path: r for r in self.rows.values() for path in r.get("images", [])}
        self.assertEqual(set(self.plan), {"t-depth", "t-depth-sea", "t-curve", "t-pair"})
        for uid, paths in self.plan.items():
            own = self.rows[uid]["images"]
            self.assertEqual(len(paths), len(own))
            self.assertEqual(len(set(paths)), len(paths))
            for path in paths:
                self.assertNotIn(path, own)
                self.assertNotEqual(owner[path]["id"], uid)
                # t-depth and t-depth-sea share a group, and other groups have pictures to offer.
                self.assertNotEqual(vision.group(owner[path]), vision.group(self.rows[uid]))

    def test_shuffle_preserves_an_intact_pair_from_another_group_in_order(self):
        target = self.rows["t-pair"]
        a, b, c = (self.rows[uid]["images"][0] for uid in ("t-depth", "t-depth-sea", "t-curve"))
        first = dict(target, id="first", split_group="other", images=[b, a])
        second = dict(first, id="second", images=[c, b])
        invalid = [dict(first, id="same-group", split_group=" " + vision.group(target).upper(), images=[a, c]),
                   dict(first, id="duplicate", images=[a, a]),
                   dict(first, id="overlap", images=[c, target["images"][0]])]
        rows = [target, first, second, *invalid, self.rows["t-curve"]]
        seen = set()
        for seed in range(16):
            plan = vision.shuffle_plan(rows, seed)
            self.assertEqual(plan, vision.shuffle_plan(rows[::-1], seed))
            seen.add(tuple(plan["t-pair"]))
            self.assertEqual(vision.build(self.suite, target, "shuffled", plan)[1], plan["t-pair"])
        self.assertEqual(seen, {(b, a), (c, b)})

    def test_shuffle_keeps_individual_selection_when_no_pair_qualifies(self):
        target = self.rows["t-pair"]
        own = target["images"]
        left, right = self.rows["t-depth"], self.rows["t-depth-sea"]
        fallback = [target, left, right]
        extra = [dict(target, id="same", images=left["images"] + right["images"]),
                 dict(left, id="overlap", images=[own[0], left["images"][0]]),
                 dict(right, id="duplicate", images=right["images"] * 2)]
        for seed in range(8):
            expected = vision.shuffle_plan(fallback, seed)
            got = vision.shuffle_plan(fallback + extra, seed)
            self.assertEqual(got["t-pair"], expected["t-pair"])
            # Splitting the donor into two rows must leave single-image selection unchanged.
            singles = [dict(target, id=f"frame-{i}", images=[path]) for i, path in enumerate(own)]
            self.assertEqual(vision.shuffle_plan([left, right, *singles], seed)["t-depth"], expected["t-depth"])

    def test_shuffle_falls_back_to_the_same_group_and_gives_up_without_a_partner(self):
        dives = [self.rows["t-depth"], self.rows["t-depth-sea"], self.rows["t-frame"]]
        plan = vision.shuffle_plan(dives, vision.SEED)
        self.assertEqual(plan, {"t-depth": self.rows["t-depth-sea"]["images"],
                                "t-depth-sea": self.rows["t-depth"]["images"]})
        self.assertEqual(vision.shuffle_plan([self.rows["t-depth"], self.rows["t-frame"]], vision.SEED), {})
        # The same picture in another row is the same bytes, so it is no substitute.
        twin = dict(self.rows["t-depth"], id="twin", split_group="twin")
        self.assertEqual(vision.shuffle_plan([self.rows["t-depth"], twin], vision.SEED), {})
        # One other picture cannot replace two.
        self.assertNotIn("t-pair", vision.shuffle_plan([self.rows["t-pair"], self.rows["t-depth"]], vision.SEED))

    def test_the_choice_depends_on_the_release_and_the_seed_alone(self):
        rows = self.suite["rows"]["test"]
        self.assertEqual(vision.shuffle_plan(rows[::-1], vision.SEED), self.plan)
        self.assertEqual(vision.shuffle_plan(rows, vision.SEED), self.plan)
        plans = {json.dumps(vision.shuffle_plan(rows, seed), sort_keys=True) for seed in range(8)}
        self.assertGreater(len(plans), 1)
        again = vision.load(self.root, self.pin)
        for item, condition in vision.tasks(again, "test", vision.SEED)[0]:
            messages, images = vision.build(again, item, condition, self.plan)
            same, same_images = vision.build(self.suite, self.rows[item["id"]], condition, self.plan)
            self.assertEqual(vision.fingerprint(messages), vision.fingerprint(same))
            first = vision.binding(item, "test", condition, "m", messages, images, self.pin, vision.SEED)
            self.assertEqual(first, vision.binding(item, "test", condition, "m", same, same_images, self.pin,
                                                   vision.SEED))
            for field, value in (("manifest", self.pin), ("split", "test"), ("condition", condition), ("model", "m"),
                                 ("seed", vision.SEED)):
                self.assertEqual(first[field], value)
            self.assertEqual(first["request_sha256"], bench.sha(json.dumps(vision.payload("m", messages))))
            other = vision.binding(item, "test", condition, "m2", messages, images, self.pin, vision.SEED)
            self.assertNotEqual(first["request_sha256"], other["request_sha256"])

    def test_a_text_request_is_exactly_this(self):
        messages, _ = vision.build(self.suite, self.rows["t-mass"], "full", self.plan)
        self.assertEqual(vision.payload("served/model", messages), {
            "model": "served/model", "temperature": 0, "top_p": 1, "reasoning_effort": "low", "max_tokens": 8192,
            "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "Nobody has weighed the frame. What is its mass to the gram?"}]})

    def test_no_answer_and_no_grading_data_in_any_request(self):
        for split in vision.HELD_OUT:
            work, plan = vision.tasks(self.suite, split, vision.SEED)
            for item, condition in work:
                sent = json.dumps(vision.build(self.suite, item, condition, plan)[0], ensure_ascii=False)
                evaluation = self.suite["eval"][split][item["id"]]
                hidden = [vision.reference(item), item["sources"][0]["locator"], item["meta"]["skill"],
                          item["concept"], "media/", "split_group", *evaluation["key_points"],
                          *evaluation.get("must_not", []), *evaluation.get("image_facts", []),
                          evaluation.get("hidden_tests", "assert step")]
                for text in hidden:
                    self.assertNotIn(json.dumps(text, ensure_ascii=False)[1:-1], sent)

    def test_changed_picture_bytes_are_noticed_on_every_use(self):
        item = self.rows["t-depth"]
        vision.build(self.suite, item, "full", self.plan)
        (self.root / item["images"][0]).write_bytes(png(99))
        with self.assertRaises(ValueError):
            vision.build(self.suite, item, "full", self.plan)
        victim = next(r for r in self.rows.values() if item["images"][0] in self.plan.get(r["id"], []))
        with self.assertRaises(ValueError):
            vision.build(self.suite, victim, "shuffled", self.plan)

    def test_what_the_reader_renders_is_checked(self):
        item, real = self.rows["t-pair"], vision.reader()

        def broken(change):
            def as_chat(*args, **kwargs):
                chat = real.as_chat(*args, **kwargs)
                change(chat)
                return chat

            return lambda: Mock(as_chat=as_chat)

        def text_of(chat):
            return next(p for p in chat["messages"][0]["content"] if p["type"] == "text")

        cases = {
            "question text changed": lambda chat: text_of(chat).update(text="\n" + text_of(chat)["text"]),
            "reordered image": lambda chat: chat["messages"][0]["content"].insert(
                1, chat["messages"][0]["content"].pop(0)),
            "missing": lambda chat: chat["messages"][0]["content"].pop(0),
            "unexpected content part": lambda chat: chat["messages"][0]["content"].append(
                chat["messages"][0]["content"].pop(0)),
            "unexpected fields in the rendered chat": lambda chat: chat.update(meta=item["meta"]),
            "unexpected message fields": lambda chat: chat["messages"][0].update(sources=item["sources"]),
            "unexpected rendered turns": lambda chat: chat["messages"].pop(),
            "only inline PNGs": lambda chat: chat["messages"][0]["content"][0]["image_url"].update(url="media/x.png"),
        }
        for message, change in cases.items():
            with self.subTest(message), patch.object(vision, "reader", broken(change)), \
                    self.assertRaisesRegex(ValueError, message):
                vision.build(self.suite, item, "full", self.plan)
        marker = dict(item, messages=[{"role": "user", "content": "Look at <image>\n<image>\n this."},
                                      item["messages"][1]])
        with self.assertRaisesRegex(ValueError, "markers"):
            vision.question(marker)


class StreamedAnswer:
    """What a server sends back, for a patched http.client connection."""

    log = []

    def __init__(self, host, port, timeout=None):
        self.address, self.sock = (host, port), Mock()

    def connect(self):
        pass

    def close(self):
        pass

    def request(self, method, path, body=None, headers=None):
        self.path = path
        StreamedAnswer.log.append({"address": self.address, "method": method, "path": path, "headers": headers,
                                   "body": json.loads(body) if body else None, "raw": body})

    def getresponse(self):
        sent = StreamedAnswer.log[-1]["body"]
        model = sent["model"] if sent else "served/model"
        chunk = {"model": model, "choices": [{"delta": {"content": "The depth is 3.12 m."}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 500, "completion_tokens": 7}}
        lines = iter([b"data: " + json.dumps(chunk).encode() + b"\n", b"data: [DONE]\n"])
        return Mock(status=200, read=lambda: json.dumps({"data": [{"id": "served/model"}]}).encode(),
                    readline=lambda size=-1: next(lines, b""))


class CollectionTest(Release):
    def test_the_request_on_the_wire_is_the_bound_request(self):
        StreamedAnswer.log = []
        item = self.suite["rows"]["test"][0]
        with patch.dict(bench.HOSTS, bench.comparison_hosts("unit"), clear=True), \
                patch("bench.http.client.HTTPConnection", StreamedAnswer):
            client = bench.Client("flash", "dummy-key", verify_stream_model=True)
            counts = self.collect(client, "flash", ids=["t-depth"], conditions=["full", "no_image"])
        self.assertEqual(counts, {"complete": 2})
        full, none = (entry["body"] for entry in StreamedAnswer.log)
        self.assertEqual(StreamedAnswer.log[0]["address"], ("127.0.0.1", 8000))
        self.assertEqual(StreamedAnswer.log[0]["path"], "/v1/chat/completions")
        records = self.records("flash")
        for entry, name in zip(StreamedAnswer.log, ("full/t-depth.json", "no_image/t-depth.json")):
            body = entry["body"]
            # The whole body, with the two streaming switches: the record binds exactly what was sent.
            self.assertEqual(body, vision.payload(client.model, body["messages"]))
            self.assertEqual(records[name]["binding"]["request_sha256"], hashlib.sha256(entry["raw"]).hexdigest())
            self.assertEqual((body["temperature"], body["reasoning_effort"], body["max_tokens"]), (0, "low", 8192))
            self.assertNotIn("tools", body)
            self.assertNotIn(vision.reference(item), json.dumps(body))
        parts = full["messages"][0]["content"]
        self.assertEqual([p["type"] for p in parts], ["image_url", "text"])
        self.assertEqual(media(base64.b64decode(parts[0]["image_url"]["url"].split(",")[1])), item["images"][0])
        self.assertEqual(none["messages"], [{"role": "user", "content": vision.question(item)}])
        self.assertEqual(records["full/t-depth.json"]["answer"], "The depth is 3.12 m.")

    def test_a_stream_from_another_model_is_a_service_error(self):
        class Other(StreamedAnswer):
            def getresponse(self):
                line = b'data: {"model": "other", "choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]}\n'
                return Mock(status=200, readline=lambda size=-1: line)

        with patch.dict(bench.HOSTS, bench.comparison_hosts("unit"), clear=True), \
                patch("bench.http.client.HTTPConnection", Other):
            client = bench.Client("flash", "dummy-key", verify_stream_model=True)
            counts = self.collect(client, "flash", ids=["t-frame"])
        self.assertEqual(counts, {"error": 1})
        record = self.records("flash")["full/t-frame.json"]
        self.assertEqual(record["status"], "pending")
        self.assertIn("unexpected model", record["error"])

    def test_any_compatible_endpoint(self):
        StreamedAnswer.log = []
        with patch("http.client.HTTPSConnection", StreamedAnswer), patch("http.client.HTTPConnection") as plain:
            client = vision.Endpoint("https://models.example.invalid:8443/api/v1/", "served/model", "key-from-a-pipe")
            client.catalog()
            counts = self.collect(client, "base", ids=["t-frame"])
            with self.assertRaisesRegex(bench.ServiceError, "does not list"):
                vision.Endpoint("https://models.example.invalid/v1", "absent", "k").catalog()
        plain.assert_not_called()
        self.assertEqual(counts, {"complete": 1})
        catalog, chat = StreamedAnswer.log[:2]
        self.assertEqual((catalog["method"], catalog["path"]), ("GET", "/api/v1/models"))
        self.assertEqual((chat["method"], chat["path"]), ("POST", "/api/v1/chat/completions"))
        self.assertEqual(chat["address"], ("models.example.invalid", 8443))
        self.assertEqual(chat["headers"]["Authorization"], "Bearer key-from-a-pipe")
        self.assertEqual(chat["body"]["model"], "served/model")
        self.assertEqual(self.records("base")["full/t-frame.json"]["binding"]["model"], "served/model")
        with patch("http.client.HTTPConnection", StreamedAnswer):
            local = vision.Endpoint("http://127.0.0.1:18000/v1", "served/model", "k")
            self.assertEqual((local.host, local.port, local.path, local.secure), ("127.0.0.1", 18000, "/v1", False))
            local.catalog()
        for url in ("http://models.example.invalid/v1", "ftp://127.0.0.1/v1", "https://user:pw@models.example.invalid/v1",
                    "https://models.example.invalid/v1?key=abc", "models.example.invalid/v1", "https://"):
            with self.subTest(url), self.assertRaises(ValueError):
                vision.Endpoint(url, "served/model", "k")

    def test_a_model_list_in_another_format_is_a_service_error(self):
        for body in (b"<html>", b"{}", b"[]", b'{"data": null}', b'{"data": "none"}', b'{"data": ["served/model"]}'):
            class Odd(StreamedAnswer):
                def getresponse(self):
                    return Mock(status=200, read=lambda: body)

            with self.subTest(body), patch("http.client.HTTPSConnection", Odd), \
                    self.assertRaisesRegex(bench.ServiceError, "model list"):
                vision.Endpoint("https://models.example.invalid/v1", "served/model", "k").catalog()

    def test_the_key_comes_from_a_descriptor_and_never_from_an_option(self):
        def pipe(text):
            reader, writer = os.pipe()
            os.write(writer, text)
            os.close(writer)
            self.addCleanup(os.close, reader)
            return reader

        self.assertEqual(vision.read_key(pipe(b"key-from-a-pipe\nsecond line\n")), "key-from-a-pipe")
        for bad in (b"", b"\n", b"two words\n", "kl\u00fcssel\n".encode()):
            with self.assertRaises(ValueError):
                vision.read_key(pipe(bad))
        with self.assertRaises(ValueError):
            vision.read_key(pipe(b"short\n"), 24)
        options = [text for action in vision.parser()._actions for text in action.option_strings]
        self.assertEqual([o for o in options if "key" in o or "token" in o or "secret" in o],
                         ["--key-fd", "--key-point-share"])
        for forbidden in ("--key", "--api-key", "--token"):
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                vision.parser().parse_args(["check", "--dataset", "x", "--sha256", "y", forbidden, "value"])
        # A key in the environment is not looked at: without one on the descriptor the command stops.
        StreamedAnswer.log = []
        argv = ["collect", "--dataset", str(self.root), "--sha256", self.pin, "--runs", str(self.tmp / "runs"),
                "--run", "trial", "--model", "base", "--base-url", "https://models.example.invalid/v1",
                "--model-name", "served/model", "--ids", "t-frame"]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "environment-key", "API_KEY": "environment-key"}), \
                patch("http.client.HTTPSConnection", StreamedAnswer):
            with self.assertRaisesRegex(ValueError, "API key"):
                run_main(*argv, "--key-fd", str(pipe(b"")))
            self.assertEqual(StreamedAnswer.log, [])
            out = run_main(*argv, "--key-fd", str(pipe(b"key-from-a-pipe\n")))
        self.assertIn('"complete": 1', out)
        self.assertEqual({entry["headers"]["Authorization"] for entry in StreamedAnswer.log},
                         {"Bearer key-from-a-pipe"})
        self.assertNotIn("key-from-a-pipe", json.dumps(self.records("base")))

    def test_the_pinned_hosts_still_work_from_the_command_line(self):
        StreamedAnswer.log = []
        reader, writer = os.pipe()
        os.write(writer, b"k" * 32 + b"\n")
        os.close(writer)
        self.addCleanup(os.close, reader)
        hosts = bench.comparison_hosts("unit")
        models = json.dumps({"data": [{"id": hosts["flash"][1], "max_model_len": 65536}]}).encode()

        class Pinned(StreamedAnswer):
            def getresponse(self):
                response = super().getresponse()
                response.read = lambda: models
                return response

        argv = ["collect", "--dataset", str(self.root), "--sha256", self.pin, "--runs", str(self.tmp / "runs"),
                "--run", "trial", "--model", "flash", "--port", "18101", "--ids", "t-frame", "--key-fd", str(reader)]
        with patch.dict(bench.HOSTS, hosts, clear=True), patch("bench.http.client.HTTPConnection", Pinned), \
                patch.dict(os.environ, {"XIAOBOTS_BENCHMARK_HOST": "evaluator"}), \
                patch("socket.gethostname", return_value="evaluator.local"):
            out = run_main(*argv)
        self.assertIn('"complete": 1', out)
        self.assertEqual({entry["address"] for entry in StreamedAnswer.log}, {("127.0.0.1", 18101)})
        self.assertEqual(self.records("flash")["full/t-frame.json"]["binding"]["model"], hosts["flash"][1])
        # Without the host pin, or with a name that is not one of the two pinned models, nothing is sent.
        StreamedAnswer.log = []
        for change in ({"env": {}}, {"model": "other"}):
            args = [a if a != "flash" else change.get("model", "flash") for a in argv]
            with patch.dict(bench.HOSTS, hosts, clear=True), patch("bench.http.client.HTTPConnection", Pinned), \
                    patch.dict(os.environ, change.get("env", {"XIAOBOTS_BENCHMARK_HOST": "evaluator"}), clear=True), \
                    patch("socket.gethostname", return_value="evaluator.local"), \
                    patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                run_main(*args)
        self.assertEqual(StreamedAnswer.log, [])

    def test_one_record_per_model_condition_and_row(self):
        client = Table("served/seeing", seeing(self.suite))
        counts = self.collect(client, "seeing")
        self.assertEqual(counts, {"complete": 16})
        records = self.records("seeing")
        self.assertEqual(len(records), 16)
        self.assertEqual(sorted({name.split("/")[0] for name in records}), ["full", "no_image", "shuffled"])
        record = records["shuffled/t-curve.json"]
        plan = vision.shuffle_plan(self.suite["rows"]["test"], vision.SEED)
        self.assertEqual(record["binding"], {
            "id": "t-curve", "manifest": self.pin, "split": "test", "condition": "shuffled", "model": "served/seeing",
            "request_sha256": record["binding"]["request_sha256"], "images": plan["t-curve"], "seed": vision.SEED,
            "max_tokens": 8192, "protocol": "marine-vision-v2"})
        self.assertEqual((record["status"], record["answer"]), ("complete", "I cannot tell without the right picture."))
        self.assertEqual(records["full/t-curve.json"]["answer"], vision.reference(self.suite["rows"]["test"][2]))
        for messages, tools, limit in client.calls:
            self.assertIsNone(tools)
            self.assertEqual(limit, vision.LIMIT)
        # A second pass asks nothing and changes nothing.
        before = tree(self.folder)
        self.assertEqual(self.collect(client, "seeing"), {"kept": 16})
        self.assertEqual(len(client.calls), 16)
        self.assertEqual(tree(self.folder), before)

    def test_ids_limit_conditions_and_jobs(self):
        client = Table("served/blind", blind_to_pictures(self.suite))
        self.assertEqual(self.collect(client, "a", ids=["t-frame", "t-depth"], conditions=["full"]), {"complete": 2})
        self.assertEqual(sorted(self.records("a")), ["full/t-depth.json", "full/t-frame.json"])
        self.assertEqual(self.collect(client, "b", limit=2), {"complete": 6})
        self.assertEqual({name.split("/")[1] for name in self.records("b")}, {"t-depth.json", "t-depth-sea.json"})
        self.assertEqual(self.collect(client, "c", ids=["t-frame", "t-curve", "t-mass"], limit=2,
                                      conditions=["no_image", "shuffled"]), {"complete": 2})
        self.assertEqual(sorted(self.records("c")), ["no_image/t-curve.json", "shuffled/t-curve.json"])
        with self.assertRaisesRegex(ValueError, "unknown row id: nope"):
            self.collect(client, "d", ids=["t-frame", "nope"])
        with self.assertRaisesRegex(ValueError, "no matching rows"):
            self.collect(client, "d", ids=["t-frame"], conditions=["shuffled"])
        serial = Table("served/blind", blind_to_pictures(self.suite), delay=0.01)
        parallel = Table("served/blind", blind_to_pictures(self.suite), delay=0.01)
        self.collect(serial, "one", jobs=1)
        self.collect(parallel, "four", jobs=4)
        self.assertEqual(serial.most, 1)
        self.assertTrue(2 <= parallel.most <= 4)
        strip = lambda records: {name: (r["binding"], r["status"], r["answer"]) for name, r in records.items()}
        self.assertEqual(strip(self.records("one")), strip(self.records("four")))
        for bad in (["--jobs", "0"], ["--jobs", "17"], ["--limit", "0"], ["--key-point-share", "0"]):
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                vision.main(["check", "--dataset", str(self.root), "--sha256", self.pin, *bad])

    def test_statuses(self):
        text = {vision.question(r): r["id"] for r in self.suite["rows"]["test"]}
        table = {q: {"t-frame": "", "t-mass": ("It weighs", "length"), "t-loss": TimeoutError(),
                     "t-step": ("", "tool_calls")}.get(uid, "fine") for q, uid in text.items()}
        counts = self.collect(Table("m", table), "m", conditions=["full"])
        self.assertEqual(counts, {"complete": 4, "empty": 1, "generation_limit": 1, "timeout": 1,
                                  "unexpected_finish": 1})
        records = self.records("m")
        self.assertEqual({name: r["status"] for name, r in records.items() if r["status"] != "complete"},
                         {"full/t-frame.json": "empty", "full/t-mass.json": "generation_limit",
                          "full/t-loss.json": "timeout", "full/t-step.json": "unexpected_finish"})
        self.assertEqual(records["full/t-mass.json"]["answer"], "It weighs")
        malformed = Mock(model="m")
        malformed.request.return_value = ({"role": "assistant", "content": None}, {"finish": "stop", "generated": 1})
        self.assertEqual(self.collect(malformed, "bad", ids=["t-frame"]), {"error": 1})

    def test_a_service_error_keeps_its_reservation_and_two_stop_the_batch(self):
        failing = Table("m", {}, default=bench.ServiceError("HTTP 400"))
        self.assertEqual(self.collect(failing, "m"), {"error": 2})
        self.assertEqual(len(failing.calls), 2)
        records = self.records("m")
        self.assertEqual(sorted(records), ["full/t-depth.json", "no_image/t-depth.json"])
        for record in records.values():
            self.assertEqual((record["status"], record["error"]), ("pending", "ServiceError: HTTP 400"))
            self.assertNotIn("answer", record)
        # Other failures are recorded by type only, in case they quote a server.
        leaky = Table("m", {}, default=ConnectionResetError("peer said: secret"))
        self.collect(leaky, "n", ids=["t-frame"])
        self.assertEqual(self.records("n")["full/t-frame.json"]["error"], "ConnectionResetError")

    def test_retry_pending_needs_the_flag_and_an_earlier_process(self):
        question = vision.question(self.suite["rows"]["test"][4])
        table = dict(blind_to_pictures(self.suite), **{question: bench.ServiceError("HTTP 503")})
        flaky = Table("m", table)
        counts = self.collect(flaky, "m", conditions=["full"])
        self.assertEqual((counts["error"], counts["complete"]), (1, 7))
        finished = {name: r for name, r in self.records("m").items() if r["status"] != "pending"}
        before, calls = tree(self.folder), len(flaky.calls)
        with self.assertRaisesRegex(ValueError, "t-frame.*--retry-pending"):
            self.collect(flaky, "m", conditions=["full"])
        # This process wrote the reservation, so the request may still be in flight.
        with self.assertRaisesRegex(ValueError, "belongs to this process"):
            self.collect(flaky, "m", conditions=["full"], retry_pending=True)
        self.assertEqual((tree(self.folder), len(flaky.calls)), (before, calls))
        later = self.records("m")["full/t-frame.json"]["created"] + 1
        fixed = Table("m", blind_to_pictures(self.suite))
        self.assertEqual(self.collect(fixed, "m", conditions=["full"], retry_pending=True, started=later),
                         {"kept": 7, "complete": 1})
        self.assertEqual(len(fixed.calls), 1)
        record = self.records("m")["full/t-frame.json"]
        self.assertEqual(record["status"], "complete")
        self.assertEqual([p["error"] for p in record["prior"]], ["ServiceError: HTTP 503"])
        for name, old in finished.items():
            self.assertEqual(self.records("m")[name], old)
        # A second failure adds to the history instead of replacing it.
        self.collect(flaky, "again", ids=["t-frame"])
        first = self.records("again")["full/t-frame.json"]["created"]
        self.collect(flaky, "again", ids=["t-frame"], retry_pending=True, started=first + 1)
        record = self.records("again")["full/t-frame.json"]
        self.assertEqual((record["status"], len(record["prior"]), record["prior"][0]["created"]), ("pending", 1, first))

    def test_requests_that_keep_failing_do_not_block_the_rest(self):
        rows = self.suite["rows"]["test"]
        refused = {vision.question(row): bench.ServiceError("HTTP 400") for row in rows[:2]}
        client = Table("m", dict(blind_to_pictures(self.suite), **refused))
        self.assertEqual(self.collect(client, "m", conditions=["full"]), {"error": 2})
        # The two are tried again last, so the other rows are collected first.
        for expected in ({"complete": 6, "error": 2}, {"kept": 6, "error": 2}):
            later = max(record["created"] for record in self.records("m").values()) + 1
            counts = self.collect(client, "m", conditions=["full"], retry_pending=True, started=later)
            self.assertEqual(counts, expected)
        statuses = {name: record["status"] for name, record in self.records("m").items()}
        self.assertEqual(sorted(name for name, status in statuses.items() if status == "pending"),
                         ["full/t-depth-sea.json", "full/t-depth.json"])
        self.assertEqual(len(self.records("m")["full/t-depth.json"]["prior"]), 2)

    def test_finished_records_are_never_overwritten(self):
        client = Table("served/blind", blind_to_pictures(self.suite))
        self.collect(client, "m", ids=["t-depth"])
        before = tree(self.folder)
        other = Table("served/other", {}, default="A different answer.")
        with self.assertRaisesRegex(ValueError, "another release, seed, model or request"):
            self.collect(other, "m", ids=["t-depth"])
        with self.assertRaisesRegex(ValueError, "another release"):
            self.collect(client, "m", ids=["t-depth"], seed=vision.SEED + 1, conditions=["shuffled"])
        with self.assertRaisesRegex(ValueError, "another release"):
            quiet(vision.collect, client, self.folder / "answers" / "m", dict(self.suite, pin="f" * 64), "test",
                  ids=["t-depth"])
        self.assertEqual(tree(self.folder), before)
        self.assertEqual(other.calls, [])
        # Even a record that vanishes behind a request is not replaced by a finished one of another kind.
        path = self.folder / "answers" / "m" / "full" / "t-frame.json"

        def finish_elsewhere(messages, tools, limit, end):
            record = vision.read(path)
            bench.atomic(path, dict(record, status="complete", answer="written by someone else"))
            return {"role": "assistant", "content": "late"}, {"finish": "stop", "generated": 1}

        racing = Mock(model="served/blind")
        racing.request.side_effect = finish_elsewhere
        with self.assertRaisesRegex(ValueError, "changed during the request"):
            self.collect(racing, "m", ids=["t-frame"])
        self.assertEqual(vision.read(path)["answer"], "written by someone else")

        def fail_after_other_writer(*args):
            finish_elsewhere(*args)
            raise bench.ServiceError("HTTP 503")

        path = self.folder / "answers" / "m" / "full" / "t-loss.json"
        racing.request.side_effect = fail_after_other_writer
        with self.assertRaisesRegex(ValueError, "changed during the request"):
            self.collect(racing, "m", ids=["t-loss"])
        self.assertEqual(vision.read(path)["answer"], "written by someone else")

    def test_every_stored_record_is_checked_before_the_first_request(self):
        # An unfinished attempt in the middle of the selection: the refusal comes before any request.
        self.collect(Table("m", {}, default=bench.ServiceError("HTTP 503")), "m", ids=["t-frame"])
        before = tree(self.folder)
        client = Table("m", blind_to_pictures(self.suite))
        for jobs in (1, 4):
            with self.subTest(jobs=jobs), self.assertRaisesRegex(ValueError, "t-frame.*--retry-pending"):
                self.collect(client, "m", conditions=["full"], jobs=jobs)
            self.assertEqual((client.calls, tree(self.folder)), ([], before))
        # A folder holds the answers of one model for one release and seed. A row that has no record
        # yet is not asked either, or the folder could never be scored.
        self.collect(Table("served/blind", blind_to_pictures(self.suite)), "one", ids=["t-depth"])
        before = tree(self.folder)
        dest = self.folder / "answers" / "one"
        same, other = Table("served/blind", {}, default="x"), Table("served/other", {}, default="x")
        for name, use in {
            "model": lambda: vision.collect(other, dest, self.suite, "test", ids=["t-frame"]),
            "seed": lambda: vision.collect(same, dest, self.suite, "test", ids=["t-frame"], seed=vision.SEED + 1),
            "release": lambda: vision.collect(same, dest, dict(self.suite, pin="f" * 64), "test", ids=["t-frame"]),
        }.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "another release, seed, model or request"):
                quiet(use)
        self.assertEqual((same.calls, other.calls, tree(self.folder)), ([], [], before))

    def test_a_damaged_record_is_named_and_nothing_is_sent(self):
        client = Table("served/blind", blind_to_pictures(self.suite))
        self.collect(client, "m", ids=["t-depth"], conditions=["full"])
        path = self.folder / "answers" / "m" / "full" / "t-depth.json"
        good, calls = path.read_bytes(), len(client.calls)
        record = json.loads(good)
        damaged = {
            "empty": b"", "cut short": good[:40], "not UTF-8": b"\xff\xfe{}", "a list": b"[]", "a text": b'"x"',
            "no binding": json.dumps({"status": "complete", "answer": "x"}).encode(),
            "binding is a list": json.dumps(dict(record, binding=[])).encode(),
            "no status": json.dumps({"binding": record["binding"]}).encode(),
            "empty answer": json.dumps(dict(record, answer="")).encode(),
            "pending without a time": json.dumps({"binding": record["binding"], "status": "pending"}).encode(),
        }
        uses = {
            "collect": lambda: self.collect(client, "m", ids=["t-frame", "t-depth"], conditions=["full"],
                                            retry_pending=True),
            "stored": lambda: vision.stored(self.folder, self.suite, "test"),
            "score": lambda: vision.score(self.folder, self.suite, "test"),
        }
        for name, raw in damaged.items():
            path.write_bytes(raw)
            for use, function in uses.items():
                if name == "pending without a time" and use != "collect":
                    continue  # Scoring skips an unfinished attempt.
                with self.subTest(damage=name, use=use), \
                        self.assertRaisesRegex(ValueError, r"full/t-depth\.json|t-depth \(full\)"):
                    function()
        self.assertEqual(len(client.calls), calls)
        self.assertEqual(sorted(self.records_names("m")), ["full/t-depth.json"])

    def records_names(self, label):
        return [str(p.relative_to(self.folder / "answers" / label))
                for p in (self.folder / "answers" / label).glob("*/*.json")]

    def test_ids_that_differ_only_by_case_get_their_own_files(self):
        def twin(splits, evals, pictures):
            item = json.loads(json.dumps(splits["test"][4]))
            item["id"] = "T-FRAME"
            item["messages"][0]["content"] += " Use capitals."
            splits["test"].append(item)
            evals["test"]["T-FRAME"] = dict(evals["test"]["t-frame"])

        names = [vision.file_name(uid) for uid in ("t-frame", "T-FRAME", "T-Frame", "sha-" + "0" * 32, "grades-a")]
        self.assertEqual(names[0], "t-frame")
        self.assertEqual(len({name.lower() for name in names}), 5)
        for name in names[1:]:
            self.assertRegex(name, "^sha-[0-9a-f]{32}$")  # Neither a second spelling nor a name the run uses itself.
        self.assertNotEqual(names[3], "sha-" + "0" * 32)
        root, pin = self.variant(twin)
        suite = vision.load(root, pin)
        dest = self.folder / "answers" / "m"
        counts = quiet(vision.collect, Table("m", blind_to_pictures(suite)), dest, suite, "test",
                       ids=["t-frame", "T-FRAME"])
        self.assertEqual(counts, {"complete": 2})
        self.assertEqual(len(list(dest.glob("full/*.json"))), 2)
        _, records = vision.stored(self.folder, suite, "test")
        self.assertEqual({uid for _, _, uid in records}, {"t-frame", "T-FRAME"})

    def test_one_collector_per_folder(self):
        dest = self.folder / "answers" / "m"
        dest.mkdir(parents=True)
        with (dest / "collect.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            client = Table("m", {}, default="x")
            with self.assertRaisesRegex(ValueError, "another collection"):
                self.collect(client, "m")
            self.assertEqual(client.calls, [])
        link = self.folder / "answers" / "link"
        link.symlink_to(dest)
        with self.assertRaisesRegex(ValueError, "unsafe"):
            self.collect(Table("m", {}, default="x"), "link")
        (dest / "full").symlink_to(self.tmp)
        with self.assertRaisesRegex(ValueError, "unsafe"):
            self.collect(Table("m", {}, default="x"), "m")


class ScoringTest(Release):
    def setUp(self):
        super().setUp()
        self.collect(Table("served/seeing", seeing(self.suite)), "seeing")
        self.collect(Table("served/blind", blind_to_pictures(self.suite)), "blind")

    def score(self, **options):
        return vision.score(self.folder, self.suite, "test", **options)

    def csv(self):
        with (self.folder / "scores.csv").open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_scores_report_and_viewer(self):
        release = tree(self.root)
        summary = self.score()
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()),
                         ["answers", "results.html", "scores.csv", "summary.json"])
        self.assertEqual(tree(self.root), release)
        self.assertEqual(json.loads((self.folder / "summary.json").read_text()), json.loads(json.dumps(summary)))
        rows = self.csv()
        self.assertEqual(len(rows), 2 * 16)
        self.assertEqual(len({(r["model"], r["condition"], r["id"]) for r in rows}), 32)
        one = next(r for r in rows if (r["model"], r["condition"], r["id"]) == ("seeing", "full", "t-curve"))
        self.assertEqual(one, {
            "model": "seeing", "condition": "full", "id": "t-curve", "split": "test", "split_group": "t-curve",
            "track": "debugging", "task_type": "reading", "domain": "training", "eval_kind": "transfer-instance",
            "answer_type": "choice", "has_image": "yes", "needs_image": "yes", "image_kinds": "loss-curve",
            "status": "complete", "auto": "pass", "key_points": "not judged", "must_not": "none", "verdict": "pass",
            "basis": "auto only", "judged_by": "", "detail": '{"chosen": ["B"]}'})
        text = next(r for r in rows if (r["model"], r["condition"], r["id"]) == ("blind", "full", "t-mass"))
        self.assertEqual((text["has_image"], text["needs_image"], text["image_kinds"], text["verdict"], text["must_not"]),
                         ("no", "-", "-", "not graded", "not judged"))
        pair = next(r for r in rows if (r["model"], r["condition"], r["id"]) == ("blind", "shuffled", "t-pair"))
        self.assertEqual((pair["needs_image"], pair["image_kinds"]), ("no", "camera-frame+camera-frame"))
        self.assertEqual(summary["models"], {"blind": "served/blind", "seeing": "served/seeing"})
        self.assertEqual((summary["manifest"], summary["split"], summary["dry_run"], summary["complete"]),
                         (self.pin, "test", False, True))
        full = summary["rates"]["seeing"]["full"]["overall"]
        # Number, choice and bytes rows are graded without a judge; points, abstain and unrun code are not.
        self.assertEqual(full, {"rows": 4, "passed": 4, "row_rate": 1.0, "groups": 3, "group_rate": 1.0,
                                "auto_only": 4, "not_graded": 4, "missing": 0})
        self.assertEqual(summary["rates"]["seeing"]["no_image"]["overall"]["passed"], 0)
        for tag in ("split", "track", "task_type", "domain", "eval_kind", "answer_type", "has_image", "needs_image",
                    "image_kinds"):
            self.assertIn(tag, summary["rates"]["seeing"]["full"]["by"])
        self.assertEqual(summary["rates"]["seeing"]["full"]["by"]["answer_type"]["number"]["passed"], 2)
        self.assertEqual(summary["rates"]["seeing"]["full"]["by"]["answer_type"]["code"]["not_graded"], 1)
        # The model that looks at the picture gains from it. The one that does not shows exactly zero.
        seen, unseen = summary["visual"]["seeing"], summary["visual"]["blind"]
        for scope in ("images", "needs_image"):
            self.assertEqual(seen[scope]["visual_gain"]["row_difference"], 1.0)
            self.assertEqual(seen[scope]["grounding"]["row_difference"], 1.0)
            self.assertEqual(seen[scope]["visual_gain"]["rows"], 3)
            self.assertEqual(unseen[scope]["visual_gain"]["row_difference"], 0.0)
            self.assertEqual(unseen[scope]["grounding"]["row_difference"], 0.0)
        pair = summary["paired"]["blind vs seeing"]
        self.assertEqual((pair["full"]["both"], pair["full"]["mcnemar_p"]), (4, 1.0))
        self.assertEqual((pair["no_image"]["only_first"], pair["no_image"]["only_second"], pair["no_image"]["rows"]),
                         (3, 0, 3))
        self.assertEqual(pair["no_image"]["mcnemar_p"], 0.25)
        self.assertEqual(pair["no_image"]["row_difference"], -1.0)
        self.assertEqual((pair["no_image"]["bootstrap"]["low"], pair["no_image"]["bootstrap"]["high"]), (-1.0, -1.0))
        page = (self.folder / "results.html").read_text()
        for item in self.suite["rows"]["test"]:
            self.assertIn(json.dumps(vision.question(item))[1:-1], page)
        self.assertEqual(page.count("data:image/png;base64,"), 5)
        for outside in ("http://", "https://", 'src="media/', "<link", "@import"):
            self.assertNotIn(outside, page)
        self.assertNotIn("DRY RUN", page)

    def test_code_runs_only_when_asked(self):
        rows = {(r["model"], r["id"]): r for r in self.csv_after()}
        self.assertEqual((rows["seeing", "t-step"]["auto"], rows["seeing", "t-step"]["verdict"]),
                         ("not graded (code)", "not graded (code)"))
        rows = {(r["model"], r["id"]): r for r in self.csv_after(run_code=True)}
        self.assertEqual((rows["seeing", "t-step"]["auto"], rows["seeing", "t-step"]["verdict"],
                          rows["seeing", "t-step"]["basis"]), ("pass", "pass", "auto only"))

    def csv_after(self, **options):
        self.score(**options)
        return [r for r in self.csv() if r["condition"] == "full"]

    def test_judge_route(self):
        _, records = vision.stored(self.folder, self.suite, "test")
        wrong_number = "The depth is 9.99 m."

        def rule(answer):
            if answer.startswith("I cannot tell"):
                return {"points": [False, False], "violations": []}
            if "mass" in answer or "Weigh" in answer:
                return None  # A reply that is not JSON.
            return {"points": [True, True], "violations": []}

        self.collect(Table("served/wrong", {}, default=wrong_number), "wrong", conditions=["full"])
        _, records = vision.stored(self.folder, self.suite, "test")
        judge = Judge(rule)
        counts = vision.judge(judge, self.folder, self.suite, "test", records)
        # Three points/abstain references, one refusal on t-pair and three wrong answers.
        self.assertEqual(counts, {"judged": 6, "not judged": 1})
        self.assertEqual(len(judge.calls), 7)
        for row in self.suite["rows"]["test"]:
            if self.evals["test"][row["id"]]["answer_type"] in {"number", "choice", "bytes", "code"}:
                self.assertTrue(all(vision.question(row) not in prompt for prompt in judge.calls))
        for prompt in judge.calls:
            for hidden in ("seeing", "blind", "wrong", "served/", "no_image", "shuffled", "condition"):
                self.assertNotIn(hidden, prompt.split("<answer>")[0].replace("wrong claim", ""))
        self.assertIn("1. says the mass is not known", next(p for p in judge.calls if "mass to the gram" in p))
        again = vision.judge(judge, self.folder, self.suite, "test", records)
        self.assertEqual((again["kept"], again["judged"], len(judge.calls)), (6, 0, 8))
        self.score()
        rows = {(r["model"], r["condition"], r["id"]): r for r in self.csv()}
        self.assertEqual(rows["seeing", "full", "t-loss"]["verdict"], "pass")
        self.assertEqual((rows["seeing", "full", "t-loss"]["basis"], rows["seeing", "full", "t-loss"]["judged_by"]),
                         ("judgement", "judge"))
        self.assertEqual(rows["seeing", "full", "t-depth"]["basis"], "auto only")
        self.assertEqual((rows["seeing", "no_image", "t-pair"]["verdict"], rows["seeing", "no_image", "t-pair"]["key_points"]),
                         ("fail", "0/2 fail"))
        # The reply that was not JSON leaves the abstain row without a verdict. It is never a pass.
        self.assertEqual((rows["seeing", "full", "t-mass"]["verdict"], rows["seeing", "full", "t-mass"]["key_points"]),
                         ("not graded", "not judged"))
        # A judge cannot be used to score an automatic row.
        self.assertEqual((rows["wrong", "full", "t-depth"]["auto"], rows["wrong", "full", "t-depth"]["key_points"],
                          rows["wrong", "full", "t-depth"]["verdict"]), ("fail", "not judged", "fail"))
        self.assertEqual(rows["seeing", "full", "t-step"]["verdict"], "not graded (code)")
        stale = self.folder / "judge" / vision.judge_path(self.folder, self.suite["rows"]["test"][6],
                                                         vision.reference(self.suite["rows"]["test"][6])).name
        record = vision.read(stale)
        bench.atomic(stale, dict(record, reply="Invalid JSON"))
        self.score()
        self.assertEqual({(r["model"], r["condition"], r["id"]): r for r in self.csv()}["seeing", "full", "t-loss"]["verdict"],
                         "not graded")
        bench.atomic(stale, dict(record, binding=dict(record["binding"], prompt_sha256="0" * 64)))
        self.score()
        rows = {(r["model"], r["condition"], r["id"]): r for r in self.csv()}
        self.assertEqual(rows["seeing", "full", "t-loss"]["verdict"], "not graded")
        bench.atomic(stale, dict(record, judgement={"points": [True], "violations": []}))
        self.score()
        self.assertEqual({(r["model"], r["condition"], r["id"]): r for r in self.csv()}["seeing", "full", "t-loss"]["verdict"],
                         "not graded")

    def test_judge_failures_are_counted_and_stop_after_two(self):
        _, records = vision.stored(self.folder, self.suite, "test")
        down = Mock(model="fake/judge")
        down.request.side_effect = bench.ServiceError("HTTP 500")
        self.assertEqual(vision.judge(down, self.folder, self.suite, "test", records), {"error": 2})
        self.assertEqual(down.request.call_count, 2)
        self.assertEqual(list((self.folder / "judge").iterdir()), [])
        cut = Mock(model="fake/judge")
        cut.request.return_value = ({"role": "assistant", "content": '{"points": [true, true], "violations": []}'},
                                    {"finish": "length", "generated": 9})
        counts = vision.judge(cut, self.folder, self.suite, "test", records)
        self.assertEqual((counts["judged"], counts["not judged"]), (0, 4))

    def test_review_route(self):
        _, records = vision.stored(self.folder, self.suite, "test")
        self.assertEqual(vision.blind(self.folder, self.suite, "test", records), 8)
        review = self.folder / "review"
        key = vision.read(self.folder / "key.json")
        packets = {p.stem: vision.read(p) for p in review.glob("*.json")}
        self.assertEqual(set(packets), {r["id"] for r in self.suite["rows"]["test"]})
        item = packets["t-depth"]
        self.assertEqual(set(item), {"id", "system", "question", "images", "reference", "answer_type", "key_points",
                                     "must_not", "image_facts", "answers"})
        self.assertEqual(item["key_points"], ["subtracts the surface pressure", "divides by density"])
        self.assertEqual(item["image_facts"], ["values that are printed only in the picture"])
        self.assertEqual(packets["t-mass"]["must_not"], ["states a specific mass as fact"])
        self.assertEqual(packets["t-loss"]["system"], "Answer in two sentences.")
        # Two distinct answers for a picture row (the reference and the refusal), one for a text row.
        self.assertEqual(sorted(item["answers"].values()), sorted(["Gauge pressure is 30.6 kPa, so the depth is 3.12 m.",
                                                                    "I cannot tell without the right picture."]))
        self.assertEqual(len(packets["t-frame"]["answers"]), 1)
        for path in item["images"]:
            self.assertEqual((review / path).read_bytes(), (self.root / path).read_bytes())
        self.assertEqual(len(list((review / "media").iterdir())), 5)
        everything = "".join(p.read_text() for p in review.glob("*.json"))
        for hidden in ("seeing", "blind", "served/", "no_image", "shuffled"):
            self.assertNotIn(hidden, everything)
        labels = {text: label for label, text in packets["t-loss"]["answers"].items()}
        entry = key["labels"][labels[vision.reference(self.suite["rows"]["test"][6])]]
        self.assertEqual(entry["id"], "t-loss")
        self.assertEqual(sorted(entry["from"]), [["blind", "full"], ["seeing", "full"]])
        with self.assertRaisesRegex(ValueError, "exist already"):
            vision.blind(self.folder, self.suite, "test", records)
        # Reviewers grade labels. The judge said otherwise, and the reviewer wins.
        vision.judge(Judge(lambda answer: {"points": [False, False], "violations": []}), self.folder, self.suite,
                     "test", records)
        grades = {label: {"points": [True, True], "violations": [], "note": "both points are there"}
                  for label in packets["t-loss"]["answers"]}
        mass = next(iter(packets["t-mass"]["answers"]))
        bench.atomic(review / "grades-first.json", grades)
        bench.atomic(review / "grades-second.json", {mass: {"points": [True, True], "violations": [1]}})
        self.score()
        rows = {(r["model"], r["condition"], r["id"]): r for r in self.csv()}
        self.assertEqual((rows["blind", "full", "t-loss"]["verdict"], rows["blind", "full", "t-loss"]["judged_by"]),
                         ("pass", "review"))
        self.assertEqual((rows["blind", "full", "t-mass"]["verdict"], rows["blind", "full", "t-mass"]["must_not"],
                          rows["blind", "full", "t-mass"]["judged_by"]), ("fail", "fail", "review"))
        self.assertEqual((rows["blind", "full", "t-pair"]["verdict"], rows["blind", "full", "t-pair"]["judged_by"]),
                         ("fail", "judge"))
        for bad, message in (({mass: {"points": [True], "violations": []}}, "malformed grade"),
                             ({mass: ["11", "fine"]}, "malformed grade"),
                             ({"0" * 20: {"points": [True, True], "violations": []}}, "unknown label"),
                             ({mass: {"points": [False, True], "violations": [1]}}, "disagree")):
            bench.atomic(review / "grades-third.json", bad)
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.score()
        (review / "grades-third.json").unlink()
        changed = vision.read(review / "t-mass.json")
        changed["key_points"] = ["gives a mass"]
        bench.atomic(review / "t-mass.json", changed)
        with self.assertRaisesRegex(ValueError, "changed review packet"):
            self.score()

    def test_damaged_judge_and_review_files_are_named(self):
        _, records = vision.stored(self.folder, self.suite, "test")
        judge = Judge(lambda answer: {"points": [True, True], "violations": []})
        vision.judge(judge, self.folder, self.suite, "test", records)
        path = min((self.folder / "judge").glob("*.json"))
        good = path.read_text()
        unreadable = {"empty": "", "cut short": good[:30], "a list": "[]", "no binding": '{"status": "judged"}'}
        for name, text in dict(unreadable, **{"empty binding": '{"binding": {}, "status": "judged"}'}).items():
            path.write_text(text)
            with self.subTest(damage=name, use="score"), self.assertRaisesRegex(ValueError, "judge/" + path.name):
                self.score()
            if name in unreadable:  # A reply bound to something else is simply asked for again.
                with self.subTest(damage=name, use="judge"), self.assertRaisesRegex(ValueError, "judge/" + path.name):
                    vision.judge(judge, self.folder, self.suite, "test", records)
        path.write_text(good)
        vision.blind(self.folder, self.suite, "test", records)
        key = self.folder / "key.json"
        good = key.read_text()
        label = next(iter(json.loads(good)["labels"]))
        bench.atomic(self.folder / "review" / "grades-one.json", {label: {"points": [True, True], "violations": []}})
        self.score()
        for name, text in {"empty": "", "a list": "[]", "no packets": "{}",
                           "labels are a list": json.dumps(dict(json.loads(good), labels=[label])),
                           "a label without its row": json.dumps(dict(json.loads(good), labels={label: {}}))}.items():
            key.write_text(text)
            with self.subTest(damage=name), self.assertRaisesRegex(ValueError, r"key\.json"):
                self.score()
        key.write_text(good)
        packet = self.folder / "review" / "t-depth.json"
        for text in ("", "[]", "{}"):
            packet.write_text(text)
            with self.subTest(packet=text), self.assertRaisesRegex(ValueError, "t-depth"):
                self.score()
        # Without the key the reviewers' grades cannot be tied to answers. They are not dropped silently.
        key.unlink()
        with self.assertRaisesRegex(ValueError, r"key\.json"):
            self.score()

    def test_partial_runs_are_marked_incomplete(self):
        self.collect(Table("served/late", blind_to_pictures(self.suite)), "late", limit=1)
        self.collect(Table("served/late", {}, default=bench.ServiceError("HTTP 500")), "late", ids=["t-frame"])
        summary = self.score()
        self.assertFalse(summary["complete"])
        late = summary["rates"]["late"]["full"]["overall"]
        self.assertEqual((late["rows"], late["passed"], late["missing"]), (1, 1, 7))
        self.assertEqual(summary["statuses"]["late"], {"complete": 3, "missing": 13})
        self.assertEqual(summary["paired"]["blind vs late"]["full"]["rows"], 1)
        self.assertIn("Incomplete", (self.folder / "results.html").read_text())

    def test_stored_answers_must_match_the_release_seed_and_request(self):
        with self.assertRaisesRegex(ValueError, "another release, seed or request"):
            vision.stored(self.folder, self.suite, "test", vision.SEED + 1)
        path = self.folder / "answers" / "seeing" / "full" / "t-depth.json"
        record = vision.read(path)
        for change, message in ((dict(record, binding=dict(record["binding"], request_sha256="0" * 64)), "another release"),
                                (dict(record, binding=dict(record["binding"], model="served/other")), "more than one model"),
                                (dict(record, answer=None), "malformed record"), (dict(record, answer="  "), "malformed record")):
            bench.atomic(path, change)
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.score()
        bench.atomic(path, record)
        stray = self.folder / "answers" / "seeing" / "full" / "t-unknown.json"
        bench.atomic(stray, record)
        with self.assertRaisesRegex(ValueError, "no such row and condition"):
            self.score()
        stray.unlink()
        shutil.rmtree(self.folder / "answers")
        with self.assertRaisesRegex(ValueError, "no answers"):
            self.score()


class CommandTest(Release):
    def args(self, action, *more):
        return [action, "--dataset", str(self.root), "--sha256", self.pin, *more]

    def test_check_counts_and_builds_every_request_without_sending(self):
        with patch.object(vision, "Client") as pinned, patch.object(vision, "Endpoint") as endpoint, \
                patch("http.client.HTTPConnection") as plain, patch("http.client.HTTPSConnection") as secure, \
                patch.object(vision, "build", wraps=vision.build) as build:
            report = json.loads(run_main(*self.args("check")))
        for unused in (pinned, endpoint, plain, secure):
            unused.assert_not_called()
        self.assertEqual(build.call_count, 3 + 16)
        self.assertEqual(report["test"], {
            "rows": 8, "images": 5, "rows_with_images": 4,
            "answer_types": {"abstain": 1, "bytes": 1, "choice": 1, "code": 1, "number": 2, "points": 2},
            "conditions": {"full": 8, "no_image": 4, "shuffled": 4}, "requests": 16, "no_shuffle_partner": [],
            "reference_fails_own_check": [], "reference_code_not_run": 1, "hidden_tests_pass_without_an_answer": []})
        self.assertEqual(report["validation"]["conditions"], {"full": 2, "no_image": 1, "shuffled": 0})
        self.assertEqual(report["validation"]["no_shuffle_partner"], ["val-depth"])
        self.assertEqual(json.loads(run_main(*self.args("check", "--run-code")))["test"]["reference_code_not_run"], 0)

    def test_check_fails_when_a_reference_fails_its_own_check(self):
        def wrong_key(splits, evals, pictures):
            evals["test"]["t-frame"]["bytes_hex"] = "01020307"

        root, pin = self.variant(wrong_key)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as stop:
            vision.main(["check", "--dataset", str(root), "--sha256", pin])
        self.assertIn("reference answer fails", str(stop.exception.code))
        self.assertEqual(json.loads(out.getvalue())["test"]["reference_fails_own_check"], ["t-frame"])

    def test_check_fails_when_hidden_tests_would_accept_any_answer(self):
        def never_called(splits, evals, pictures):
            evals["test"]["t-step"]["hidden_tests"] = "def test_step():\n    assert step(1, 5) == 4\n"

        root, pin = self.variant(never_called)
        # Nothing of the release is run without the flag, so nothing is found.
        report = json.loads(run_main("check", "--dataset", str(root), "--sha256", pin))
        self.assertEqual(report["test"]["hidden_tests_pass_without_an_answer"], [])
        self.assertEqual(report["test"]["reference_code_not_run"], 1)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as stop:
            vision.main(["check", "--dataset", str(root), "--sha256", pin, "--run-code"])
        self.assertIn("hidden tests", str(stop.exception.code))
        report = json.loads(out.getvalue())
        self.assertEqual(report["test"]["hidden_tests_pass_without_an_answer"], ["t-step"])
        self.assertEqual(report["test"]["reference_fails_own_check"], [])
        good = json.loads(run_main(*self.args("check", "--run-code")))
        self.assertEqual(good["test"]["hidden_tests_pass_without_an_answer"], [])

    def test_dry_run_shows_the_whole_pipeline_and_says_what_it_is(self):
        runs = self.tmp / "dry"
        with patch("http.client.HTTPConnection") as plain, patch("http.client.HTTPSConnection") as secure:
            out = run_main(*self.args("dry-run", "--runs", str(runs)))
        plain.assert_not_called()
        secure.assert_not_called()
        self.assertGreaterEqual(out.count("DRY RUN"), 3)
        run = runs / "dry-run"
        self.assertTrue(vision.read(run / "DRY-RUN.json")["dry_run"])
        for split in ("validation", "test"):
            summary = vision.read(run / split / "summary.json")
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["models"], {"echo-reference": "dry-run/echo-reference",
                                                 "echo-wrong": "dry-run/echo-wrong"})
            self.assertIn("DRY RUN. No model was asked.", (run / split / "results.html").read_text())
            self.assertTrue((run / split / "scores.csv").is_file())
            self.assertTrue((run / split / "review").is_dir())
        summary = vision.read(run / "test" / "summary.json")
        good, bad = summary["rates"]["echo-reference"], summary["rates"]["echo-wrong"]
        self.assertEqual((good["full"]["overall"]["passed"], good["full"]["overall"]["rows"]), (7, 7))
        self.assertEqual(good["full"]["overall"]["not_graded"], 1)  # The code row: nothing was run.
        self.assertEqual(bad["full"]["overall"]["passed"], 0)
        self.assertEqual(summary["visual"]["echo-reference"]["needs_image"]["visual_gain"]["row_difference"], 1.0)
        self.assertLess(summary["paired"]["echo-reference vs echo-wrong"]["full"]["mcnemar_p"], 0.05)
        # A dry run cannot be taken for a trial, and cannot be written over.
        with self.assertRaisesRegex(ValueError, "exists already"):
            run_main(*self.args("dry-run", "--runs", str(runs)))
        with self.assertRaisesRegex(ValueError, "holds a dry run"):
            run_main(*self.args("score", "--runs", str(runs), "--run", "dry-run"))
        # The same holds for a dry run that stopped half way.
        broken = self.tmp / "broken"
        with patch.object(vision, "score", side_effect=ValueError("stopped")), \
                self.assertRaisesRegex(ValueError, "stopped"):
            run_main(*self.args("dry-run", "--runs", str(broken)))
        self.assertTrue(vision.read(broken / "dry-run" / "DRY-RUN.json")["dry_run"])
        self.assertFalse((broken / "dry-run" / "validation" / "summary.json").exists())
        with self.assertRaisesRegex(ValueError, "holds a dry run"):
            run_main(*self.args("blind", "--runs", str(broken), "--run", "dry-run"))
        default = run_main(*self.args("dry-run", "--run-code"))
        where = Path(default.strip().splitlines()[-1].split(": ", 1)[1])
        self.addCleanup(shutil.rmtree, where.parent, True)
        self.assertTrue(where.is_relative_to(Path(tempfile.gettempdir()).resolve()))
        rates = vision.read(where / "test" / "summary.json")["rates"]
        self.assertEqual(rates["echo-reference"]["full"]["overall"]["rows"], 8)

    def test_blind_judge_and_score_from_the_command_line(self):
        base = ["--runs", str(self.tmp / "runs"), "--run", "trial"]
        with self.assertRaisesRegex(ValueError, "no answers for the test split"):
            run_main(*self.args("score", *base))
        self.collect(Table("served/blind", blind_to_pictures(self.suite)), "blind")
        self.assertIn("8 review packets", run_main(*self.args("blind", *base)))
        reader, writer = os.pipe()
        os.write(writer, b"judge-key\n")
        os.close(writer)
        self.addCleanup(os.close, reader)

        class Judging(StreamedAnswer):
            def getresponse(self):
                response = super().getresponse()
                chunk = {"choices": [{"delta": {"content": '{"points": [true, true], "violations": []}'},
                                      "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 9}}
                lines = iter([b"data: " + json.dumps(chunk).encode() + b"\n", b"data: [DONE]\n"])
                response.readline = lambda size=-1: next(lines, b"")
                return response

        StreamedAnswer.log = []
        with patch("http.client.HTTPSConnection", Judging):
            out = run_main(*self.args("judge", *base, "--base-url", "https://judge.example.invalid/v1",
                                      "--model-name", "served/model", "--key-fd", str(reader)))
        self.assertEqual(json.loads(out), {"judged": 3})
        sent = [entry["body"] for entry in StreamedAnswer.log if entry["body"]]
        self.assertEqual({(body["temperature"], body["reasoning_effort"], body["max_tokens"]) for body in sent},
                         {(0, "low", vision.JUDGE_LIMIT)})
        out = run_main(*self.args("score", *base, "--run-code", "--key-point-share", "1"))
        self.assertIn('"passed": 8', out)
        self.assertTrue(out.strip().endswith("results.html"))
        self.assertEqual(vision.read(self.folder / "summary.json")["key_point_rule"], "share 1.0")
        for missing in (["collect", "--run", "trial"], ["score"], ["judge", *base],
                        ["collect", *base, "--model", "x", "--base-url", "https://judge.example.invalid/v1"]):
            with self.subTest(missing), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                run_main(*self.args(missing[0], *missing[1:]))

    def test_results_stay_out_of_the_checkout_and_the_release(self):
        for runs in (self.root, self.root / "media", vision.CODE):
            with self.subTest(runs), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                run_main(*self.args("score", "--runs", str(runs), "--run", "trial"))
        inside = self.tmp / "holder"
        inside.mkdir()
        root, pin = self.variant()
        moved = inside / "trial" / "release"
        moved.parent.mkdir()
        root.rename(moved)
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            vision.main(["score", "--dataset", str(moved), "--sha256", pin, "--runs", str(inside), "--run", "trial"])
        link = self.tmp / "linked-runs"
        link.symlink_to(self.tmp / "runs")
        with self.assertRaisesRegex(ValueError, "unsafe run folder"):
            run_main(*self.args("score", "--runs", str(link), "--run", "trial"))
        self.run.mkdir(parents=True)
        self.folder.symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, "unsafe split folder"):
            run_main(*self.args("score", "--runs", str(self.run.parent), "--run", "trial"))

    def test_benchmark_launcher_keeps_vision_opt_in(self):
        # Exercise only the argument builder. All subprocesses use local stubs.
        stubs = self.tmp / "stubs"
        stubs.mkdir()
        for name, cmd in {"docker": 'printf "%s\\n" "$@"', "hostname": "echo mock",
                          "python3": 'if [ "$2" = "-c" ]; then echo 8000 flash; else echo "$PATH"; fi'}.items():
            path = stubs / name
            path.write_text("#!/bin/bash\n" + cmd + "\n")
            path.chmod(0o700)
        for utility in ("dirname", "sort", "wc", "id"):
            (stubs / utility).symlink_to(shutil.which(utility))
        env = {"PATH": str(stubs), "GPU_IDS": "0,1,2,3", "XIAOBOTS_BENCHMARK_HOST": "mock",
               "XIAOBOTS_BENCHMARK_KEY_FILE": str(stubs / "hostname"),
               "XIAOBOTS_VLLM_IMAGE": "vllm/vllm-openai@sha256:" + "f" * 64}
        for enabled in (False, True):
            if enabled:
                env["XIAOBOTS_BENCHMARK_VISION"] = "1"
            cmd = ["/bin/bash", "ops/serve.sh", "flash"]
            args = subprocess.check_output(cmd, env=env, cwd=vision.CODE, text=True).splitlines()
            self.assertEqual("--language-model-only" in args, not enabled)
            self.assertEqual("--limit-mm-per-prompt" in args, enabled)
            if enabled:
                limit = json.loads(args[args.index("--limit-mm-per-prompt") + 1])
                self.assertEqual(limit, {"image": 2})
                # The launcher's limit must cover what a row of the release may carry.
                self.assertGreaterEqual(limit["image"], self.suite["settings"]["max_images_per_row"])


class ReaderChoiceTest(unittest.TestCase):
    def test_a_missing_package_is_told_from_a_reader_that_fails(self):
        def lacking(root, pin):
            try:
                raise ModuleNotFoundError("No module named 'PIL'", name="PIL")
            except ImportError as error:
                raise ValueError("train.jsonl line 2: malformed input") from error

        def broken(root, pin):
            raise ValueError("train.jsonl line 2: malformed input")

        self.assertEqual(missing_package(SimpleNamespace(load_verified=lacking)), "PIL")
        # A reader that fails for another reason is used, so that the tests show the failure.
        self.assertIsNone(missing_package(SimpleNamespace(load_verified=broken)))
        self.assertIsNone(missing_package(STAND_IN))

    def test_the_choice_can_be_forced(self):
        with patch.dict(os.environ, {"XIAOBOTS_VISION_TEST_READER": "stand-in"}):
            kind, reader, why = shared_reader()
        self.assertEqual((kind, reader), ("stand-in", STAND_IN))
        self.assertIn("XIAOBOTS_VISION_TEST_READER", why)
        with patch.dict(os.environ, {"XIAOBOTS_VISION_TEST_READER": "other"}), self.assertRaises(ValueError):
            shared_reader()
        self.assertIn(KIND, ("real", "stand-in"))
        self.assertEqual(bool(WHY), KIND == "stand-in")


@unittest.skipUnless(SAMPLE, "the sample release is not on this machine; set XIAOBOTS_SAMPLE_RELEASE")
class SampleReleaseTest(unittest.TestCase):
    def setUp(self):
        self.pin = hashlib.sha256((SAMPLE / "manifest.json").read_bytes()).hexdigest()
        self.before = tree(SAMPLE)
        self.addCleanup(lambda: self.assertEqual(tree(SAMPLE), self.before))

    def test_check(self):
        report = json.loads(run_main("check", "--dataset", str(SAMPLE), "--sha256", self.pin))
        self.assertEqual(report["validation"], {
            "rows": 3, "images": 2, "rows_with_images": 2, "answer_types": {"choice": 1, "code": 1, "number": 1},
            "conditions": {"full": 3, "no_image": 2, "shuffled": 2}, "requests": 7, "no_shuffle_partner": [],
            "reference_fails_own_check": [], "reference_code_not_run": 1, "hidden_tests_pass_without_an_answer": []})
        # The test split of the sample has one picture, so nothing can stand in for it.
        self.assertEqual(report["test"], {
            "rows": 4, "images": 1, "rows_with_images": 1,
            "answer_types": {"abstain": 1, "bytes": 1, "number": 1, "points": 1},
            "conditions": {"full": 4, "no_image": 1, "shuffled": 0}, "requests": 5,
            "no_shuffle_partner": ["sample-t01"], "reference_fails_own_check": [], "reference_code_not_run": 0,
            "hidden_tests_pass_without_an_answer": []})
        report = json.loads(run_main("check", "--dataset", str(SAMPLE), "--sha256", self.pin, "--run-code"))
        self.assertEqual((report["validation"]["reference_fails_own_check"], report["validation"]["reference_code_not_run"],
                          report["validation"]["hidden_tests_pass_without_an_answer"]), ([], 0, []))

    def test_requests_and_marker_rule(self):
        suite = vision.load(SAMPLE, self.pin)
        work, plan = vision.tasks(suite, "validation", vision.SEED)
        rows = {r["id"]: r for r in suite["rows"]["validation"]}
        self.assertEqual(plan, {"sample-v01": rows["sample-v03"]["images"], "sample-v03": rows["sample-v01"]["images"]})
        messages, images = vision.build(suite, rows["sample-v01"], "full", plan)
        self.assertEqual(messages[0]["content"][-1],
                         {"type": "text", "text": "How deep did the vehicle go in fresh water? Give metres."})
        self.assertEqual(images, rows["sample-v01"]["images"])
        self.assertEqual(vision.build(suite, rows["sample-v01"], "no_image", plan)[0],
                         [{"role": "user", "content": "How deep did the vehicle go in fresh water? Give metres."}])
        self.assertEqual(vision.build(suite, rows["sample-v01"], "shuffled", plan)[1], rows["sample-v03"]["images"])

    def test_collect_grade_and_report_with_fake_models(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        suite = vision.load(SAMPLE, self.pin)
        for split in vision.HELD_OUT:
            folder = Path(tmp.name).resolve() / "trial" / split
            for label, table in (("seeing", seeing(suite)), ("blind", blind_to_pictures(suite))):
                quiet(vision.collect, Table("served/" + label, table), folder / "answers" / label, suite, split, jobs=2)
            _, records = vision.stored(folder, suite, split)
            vision.judge(Judge(lambda answer: {"points": [not answer.startswith("I cannot")] * 2, "violations": []}),
                         folder, suite, split, records)
            summary = vision.score(folder, suite, split, run_code=True)
            self.assertTrue(summary["complete"])
            for label in ("seeing", "blind"):
                full = summary["rates"][label]["full"]["overall"]
                self.assertEqual((full["passed"], full["rows"], full["not_graded"]),
                                 (len(suite["rows"][split]),) * 2 + (0,))
            self.assertEqual(summary["visual"]["seeing"]["needs_image"]["visual_gain"]["row_difference"], 1.0)
            self.assertEqual(summary["visual"]["blind"]["needs_image"]["visual_gain"]["row_difference"], 0.0)
            if split == "validation":
                self.assertEqual(summary["visual"]["seeing"]["images"]["grounding"]["row_difference"], 1.0)
            else:
                self.assertEqual(summary["visual"]["seeing"]["images"]["grounding"]["rows"], 0)
            self.assertIn("data:image/png;base64,", (folder / "results.html").read_text())

    def test_dry_run(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = run_main("dry-run", "--dataset", str(SAMPLE), "--sha256", self.pin, "--runs", tmp.name, "--run-code")
        self.assertIn("DRY RUN", out)
        summary = vision.read(Path(tmp.name).resolve() / "dry-run" / "validation" / "summary.json")
        self.assertEqual(summary["rates"]["echo-reference"]["full"]["overall"]["passed"], 3)
        self.assertEqual(summary["rates"]["echo-wrong"]["full"]["overall"]["passed"], 0)


if __name__ == "__main__":
    unittest.main()
