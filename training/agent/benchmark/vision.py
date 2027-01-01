"""Held-out evaluation on a pinned multimodal release (schema xiaobots-marine-v2).

One answer per model, condition and row. Every release is treated as confidential: it and every
result stay outside the checkout.

    vision.py check    offline: counts per held-out split; every request is built once, none is sent
    vision.py dry-run  offline: the whole pipeline with two built-in echo "models"
    vision.py collect  ask one model, through a pinned host or any OpenAI-compatible endpoint
    vision.py blind    write review packets that name neither the model nor the condition
    vision.py judge    ask a judge model about the key points and forbidden claims of each answer
    vision.py score    grade, then write scores.csv, summary.json and results.html into the run folder
"""

import argparse
import base64
import concurrent.futures
import hashlib
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import grading
import vision_report
from bench import Client, DEADLINE, HOSTS, ServiceError, atomic, now, run_name, sha
from code_checks import fingerprint
from paths import CODE, REPO, ROOT

sys.path.insert(0, str(CODE.parent / "sft"))

SCHEMA = "xiaobots-marine-v2"
HELD_OUT = ("validation", "test")
CONDITIONS = ("full", "no_image", "shuffled")
MODELS = ("flash", "flash-sft")  # The two pinned hosts of a comparison trial.
LIMIT = 8192  # Generated tokens for one answer.
SEED = 1  # Fixes which pictures the shuffled condition shows.
PROTOCOL = "marine-vision-v2"
FINISHED = {"complete", "empty", "timeout", "generation_limit", "unexpected_finish"}
JUDGE_LIMIT = 2048
JUDGE_DEADLINE = 600
STARTED = time.time()  # A pending record older than this was left by an earlier process.
SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
# A row id that may be a file name as it stands: no capitals, because some file systems ignore case,
# and not the start of a name that a run folder uses itself.
PLAIN = re.compile(r"(?!sha-|grades-)[a-z0-9][a-z0-9._-]{0,99}")


def reader():
    """The four shared names of the release reader in sft/multimodal.py. Nothing else is taken from it.

    Returns an object with load_verified, load_manifest, load_eval and as_chat.
    """
    from multimodal import as_chat, load_eval, load_manifest, load_verified

    return SimpleNamespace(load_verified=load_verified, load_manifest=load_manifest, load_eval=load_eval,
                           as_chat=as_chat)


def need(condition, message):
    """Raise ValueError with the message unless the condition holds. Returns nothing."""
    if not condition:
        raise ValueError(message)


def unique_keys(pairs):
    """Refuse a JSON object that repeats a key. Returns the object as a dict."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def read(path):
    """Read one JSON file of a run; symlinks and repeated keys are refused, and a damaged file is named.

    Returns its content.
    """
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("unsafe benchmark path")
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    except ValueError as error:  # Empty, cut short, not UTF-8, not JSON, or a repeated key.
        raise ValueError(f"{path.parent.name}/{path.name}: not a readable JSON file ({error})") from None


def load_record(path):
    """Read a stored answer or judge reply: an object with a binding and a status. Returns it."""
    item = read(path)
    need(isinstance(item, dict) and isinstance(item.get("binding"), dict) and isinstance(item.get("status"), str),
         f"{path.parent.name}/{path.name}: not a record of this benchmark")
    if item["status"] in FINISHED:
        need(isinstance(item.get("answer"), str) and (item["status"] != "complete" or item["answer"].strip()),
             f"{path.parent.name}/{path.name}: malformed record (invalid answer)")
    return item


def group(row):
    """The split group of a row, as the builder compares groups. Returns text."""
    return row["split_group"].strip().casefold()


def question(row):
    """The user's text as the model must receive it: no image marker and no line break after one. Returns text."""
    text = next(m["content"] for m in row["messages"] if m["role"] == "user")
    prefix = "<image>\n" * len(row.get("images") or [])
    need(text.startswith(prefix) and "<image>" not in text[len(prefix):],
         "image markers must open the question, one per image")
    return text[len(prefix):]


def reference(row):
    """The reference answer of a held-out row. Returns text."""
    return row["messages"][-1]["content"]


def load(root, pin):
    """Read the held-out splits and their grading data without opening the training rows or media.

    Returns {"root", "pin", "settings", "rows": {split: [row]}, "eval": {split: {row id: object}}}.
    """
    need(not Path(root).is_symlink(), "unsafe release folder")
    root = Path(root).resolve()
    need(not root.is_relative_to(REPO), "keep the release outside the checkout")
    shared = reader()
    manifest = shared.load_manifest(root, pin)
    need(manifest.get("schema") == SCHEMA, f"expected a {SCHEMA} release")
    settings = manifest.get("settings") or {}
    most = settings.get("max_images_per_row")
    need(type(most) is int and most >= 0, "the manifest must state settings.max_images_per_row")
    splits = shared.load_verified(root, pin, held_out_only=True)
    suite = {"root": root, "pin": pin, "settings": settings, "rows": {}, "eval": {}}
    for split in HELD_OUT:
        rows = suite["rows"][split] = list(splits[split])
        evals = suite["eval"][split] = shared.load_eval(root, pin, split)
        ids = [row["id"] for row in rows]
        need(len(set(ids)) == len(ids) and set(evals) == set(ids),
             f"{split}: rows and grading data do not match one to one")
        for row in rows:
            try:
                roles = [m["role"] for m in row["messages"]]
                need(roles in (["user", "assistant"], ["system", "user", "assistant"]) and not row.get("tools")
                     and not row["messages"][-1].get("tool_calls"),
                     "a held-out row has one user turn and one answer, without tools")
                need(len(row.get("images") or []) <= most, "more images than settings.max_images_per_row")
                question(row)
                grading.check_eval(evals[row["id"]], bool(row.get("images")))
            except ValueError as error:
                raise ValueError(f"{split} row {row['id']}: {error}") from None
    return suite


def shuffle_plan(rows, seed):
    """Choose, for every row with images, the pictures of other rows shown under the shuffled condition.

    Prefer intact, ordered pairs from a different split group. Otherwise select pictures individually,
    preferring other groups. Exclude the row's own pictures and duplicates by content hash.
    The choice depends only on the rows of the split and the seed.
    Returns {row id: [media paths]}; a row is left out when the split has too few other pictures.
    """
    plan = {}
    for row in rows:
        own = row.get("images") or []
        if not own:
            continue
        far, near = set(), set()
        pairs = []
        for other in rows:
            if other is not row:
                images = other.get("images") or []
                same_group = group(other) == group(row)
                available = set(images) - set(own)
                (near if same_group else far).update(available)
                if not same_group and len(own) == len(images) == len(available) == 2:
                    pairs.append(other)
        if pairs:
            donor = min(pairs, key=lambda other: hashlib.sha256(
                f"{seed}\n{row['id']}\npair\n{other['id']}".encode()).digest())
            plan[row["id"]] = list(donor["images"])
            continue
        picked = []
        for slot in range(len(own)):
            pool = (far - set(picked)) or (near - far - set(picked))
            if not pool:
                break
            picked.append(min(pool, key=lambda path: hashlib.sha256(
                f"{seed}\n{row['id']}\n{slot}\n{path}".encode()).digest()))
        if len(picked) == len(own):
            plan[row["id"]] = picked
    return plan


def conditions_of(row, plan):
    """The conditions a row is asked under. Returns a list."""
    if not row.get("images"):
        return ["full"]
    return ["full", "no_image"] + (["shuffled"] if row["id"] in plan else [])


def build(suite, row, condition, plan):
    """The messages of one condition, without the answer, and the pictures inlined in them.

    The shared reader renders the row; this checks the result: the exact question text, only the
    expected image bytes in the expected order, and no other field of the row.
    Returns (messages, [media paths]).
    """
    own = list(row.get("images") or [])
    if condition == "shuffled":
        need(row["id"] in plan, "no other picture to show under the shuffled condition")
        expected = list(plan[row["id"]])
        need(len(expected) == len(own) and not set(expected) & set(own), "a shuffled picture repeats the row's own")
    else:
        need(condition in ("full", "no_image") and (own or condition == "full"), f"no {condition} condition")
        expected = own if condition == "full" else []
    images = {"full": "full", "no_image": "none"}.get(condition, expected)
    chat = reader().as_chat(row, suite["root"], images=images)
    need(set(chat) <= {"messages", "tools"} and not chat.get("tools"), "unexpected fields in the rendered chat")
    messages = chat["messages"]
    need(len(messages) == len(row["messages"]) and messages[-1]["role"] == "assistant", "unexpected rendered turns")
    messages, sent = messages[:-1], []  # The reference answer never enters a request.
    for message, stored in zip(messages, row["messages"]):
        need(set(message) == {"role", "content"} and message["role"] == stored["role"], "unexpected message fields")
        content = message["content"]
        if message["role"] != "user":
            need(content == stored["content"], "changed system message")
            continue
        text = ""
        for part in content if isinstance(content, list) else [{"type": "text", "text": content}]:
            if part.get("type") == "text":
                need(set(part) == {"type", "text"}, "unexpected fields in a text part")
                text += part["text"]
                continue
            need(part.get("type") == "image_url" and set(part) == {"type", "image_url"}
                 and set(part["image_url"]) <= {"url", "detail"} and not text, "unexpected content part")
            prefix, _, data = part["image_url"]["url"].partition(",")
            need(prefix == "data:image/png;base64", "only inline PNGs are allowed")
            sent.append("media/" + hashlib.sha256(base64.b64decode(data, validate=True)).hexdigest() + ".png")
        need(text == question(row), "the question text changed on its way into the request")
        if not sent:
            message["content"] = text  # A request without pictures is plain text.
    need(sent == expected, "changed, missing or reordered image bytes")
    return messages, sent


def payload(model, messages):
    """The body that bench.Client.request sends for one answer, key for key. Returns a dict."""
    return {"model": model, "messages": messages, "temperature": 0, "top_p": 1, "reasoning_effort": "low",
            "max_tokens": LIMIT, "stream": True, "stream_options": {"include_usage": True}}


def binding(row, split, condition, model, messages, images, pin, seed):
    """What a stored answer is tied to: the release, the split, the condition, the model and the exact request.

    Returns a dict.
    """
    return {"id": row["id"], "manifest": pin, "split": split, "condition": condition, "model": model,
            "request_sha256": sha(json.dumps(payload(model, messages))), "images": images, "seed": seed,
            "max_tokens": LIMIT, "protocol": PROTOCOL}


def tasks(suite, split, seed, conditions=CONDITIONS, ids=None, limit=None):
    """The (row, condition) pairs of a split in file order, after --ids and --limit.

    Returns (pairs, plan); the plan always covers the whole split.
    """
    rows = suite["rows"][split]
    plan = shuffle_plan(rows, seed)
    if ids is not None:
        unknown = set(ids) - {row["id"] for row in rows}
        need(not unknown, "unknown row id: " + ", ".join(sorted(unknown)))
        rows = [row for row in rows if row["id"] in set(ids)]
    if limit is not None:
        rows = rows[:limit]
    return [(row, c) for row in rows for c in conditions_of(row, plan) if c in conditions], plan


def check(suite, seed=SEED, run_code=False):
    """Count the held-out rows and build every request once. Nothing is sent.

    Each reference answer is also put through its own automatic check, because a row whose reference
    fails cannot be scored fairly. With run_code the hidden tests of each code row are also run
    against a function that does nothing: tests that pass then would pass for any answer.
    Returns {split: {"rows", "images", "rows_with_images", "answer_types", "conditions", "requests",
    "no_shuffle_partner", "reference_fails_own_check", "reference_code_not_run",
    "hidden_tests_pass_without_an_answer"}}.
    """
    report = {}
    for split in HELD_OUT:
        rows = suite["rows"][split]
        coded = [suite["eval"][split][row["id"]] | {"id": row["id"]} for row in rows
                 if suite["eval"][split][row["id"]]["answer_type"] == "code"] if run_code else []
        work, plan = tasks(suite, split, seed)
        for row, condition in work:
            build(suite, row, condition, plan)
        results = {row["id"]: grading.automatic(reference(row), suite["eval"][split][row["id"]],
                                                question=question(row), run_code=run_code)["result"]
                   for row in rows}
        report[split] = {
            "rows": len(rows),
            "images": sum(len(row.get("images") or []) for row in rows),
            "rows_with_images": sum(bool(row.get("images")) for row in rows),
            "answer_types": dict(sorted(Counter(suite["eval"][split][row["id"]]["answer_type"]
                                                for row in rows).items())),
            "conditions": {c: sum(c == done for _, done in work) for c in CONDITIONS},
            "requests": len(work),
            "no_shuffle_partner": [row["id"] for row in rows if row.get("images") and row["id"] not in plan],
            "reference_fails_own_check": [i for i, r in results.items() if r in ("fail", "timeout")],
            "reference_code_not_run": sum(r == grading.NOT_RUN for r in results.values()),
            "hidden_tests_pass_without_an_answer": [e["id"] for e in coded
                                                    if grading.idle_tests(e["hidden_tests"], e["entry_point"])],
        }
    return report


class Endpoint(Client):
    """Any OpenAI-compatible chat endpoint, with the request method of bench.Client."""

    def __init__(self, base_url, model, key):
        url = urlsplit(base_url)
        local = url.hostname in ("127.0.0.1", "localhost", "::1")
        need(url.scheme in ("http", "https") and url.hostname and not (url.username or url.password)
             and not (url.query or url.fragment) and (url.scheme == "https" or local),
             "use an https base URL, or http on the loopback address, without credentials or a query")
        self.secure, self.host = url.scheme == "https", url.hostname
        self.port = url.port or (443 if self.secure else 80)
        self.path = url.path.rstrip("/")
        self.model, self.verify_stream_model = model, False
        self.headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        self.lock = threading.Lock()
        self.streams = set()
        self.cancelled = False

    def connection(self, timeout):
        """A connection to the endpoint; nothing is sent yet. Returns an http.client connection."""
        kind = http.client.HTTPSConnection if self.secure else http.client.HTTPConnection
        return kind(self.host, self.port, timeout=timeout)

    def catalog(self):
        """Check that the endpoint lists the model. Returns nothing."""
        conn = self.connection(30)
        try:
            conn.request("GET", self.path + "/models", headers=self.headers)
            res = conn.getresponse()
            if res.status != 200:
                raise ServiceError("catalog HTTP " + str(res.status))
            try:
                listed = [m.get("id") for m in json.load(res)["data"]]
            except (ValueError, LookupError, TypeError, AttributeError):
                raise ServiceError("the model list of the endpoint is not in the expected format") from None
            if self.model not in listed:
                raise ServiceError("the endpoint does not list this model")
        finally:
            conn.close()


def read_key(fd=0, least=1):
    """One line from standard input or another inherited descriptor; never the command line or the environment.

    Returns the key.
    """
    with os.fdopen(fd, encoding="ascii", errors="replace", closefd=False) as stream:
        key = stream.readline().strip()
    need(len(key) >= least and key.isascii() and key.isprintable() and " " not in key,
         "expected the API key as one line on standard input or on --key-fd")
    return key


def attempt(client, messages):
    """One request, one answer. Private reasoning is not kept.

    Returns (status, answer text, statistics).
    """
    try:
        answer, stats = client.request(messages, None, LIMIT, now() + DEADLINE)
    except TimeoutError:
        return "timeout", "", {}
    if (answer.get("role") != "assistant" or not isinstance(answer.get("content"), str)
            or type(stats.get("generated")) is not int or stats["generated"] < 0):
        raise ServiceError("malformed response or token accounting")
    text = answer["content"]
    if stats.get("finish") == "length":
        return "generation_limit", text, stats
    if stats.get("finish") != "stop" or answer.get("tool_calls"):
        return "unexpected_finish", text, stats
    return ("complete" if text.strip() else "empty"), text, stats


def file_name(row_id):
    """A file name for a row id. Any id that is not plain is stored under its hash, so two ids never share a file.

    Returns text.
    """
    return row_id if PLAIN.fullmatch(row_id) else "sha-" + sha(row_id)[:32]


def record_path(dest, condition, row):
    """Where the answer of one condition and row is stored in a model's folder. Returns a path."""
    return dest / condition / (file_name(row["id"]) + ".json")


def earlier(path, tie, started, retry_pending):
    """What an earlier attempt left at a record path, checked against the request that is due. Nothing is written.

    Returns None when there is no record, "kept" for a finished one, or the unfinished record when it
    may be tried again; raises ValueError for every other record.
    """
    if not path.exists():
        return None
    name = f"{path.parent.name}/{path.name}"
    old = load_record(path)
    need(old["binding"] == tie, f"{name}: stored for another release, seed, model or request")
    if old["status"] in FINISHED:
        return "kept"
    where = f"{tie['id']} ({tie['condition']})"
    need(old["status"] == "pending" and type(old.get("created")) in (int, float)
         and isinstance(old.get("prior", []), list), f"{where}: unknown record status ({name})")
    need(retry_pending, f"{where} has an unfinished attempt; look at it, then rerun with --retry-pending")
    need(old["created"] < started, f"{where}: the unfinished attempt belongs to this process")
    return old


def ask(client, path, tie, messages, started, retry_pending):
    """Ask once and store the answer. A finished record is never replaced.

    A reservation is written before the request, so a crash cannot lead to a silent second try.
    Returns the new status, "kept" for a record that was already finished, or "error" for a service
    failure, which leaves the reservation in place with a note.
    """
    record = {"binding": tie, "status": "pending", "created": time.time()}
    previous = earlier(path, tie, started, retry_pending)
    if previous == "kept":
        return "kept"
    if previous:
        record["prior"] = previous.get("prior", []) + [{k: previous[k] for k in ("created", "error") if k in previous}]
        atomic(path, record)
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream)
    try:
        status, answer, stats = attempt(client, messages)
    except Exception as error:  # noqa: BLE001 - keep the reservation, without logging what a server echoed
        need(load_record(path) == record, f"{path.name} changed during the request")
        atomic(path, dict(record, error=type(error).__name__
                          + (": " + str(error)[:200] if isinstance(error, ServiceError) else "")))
        return "error"
    need(load_record(path) == record, f"{path.name} changed during the request")
    atomic(path, dict(record, status=status, answer=answer, stats=stats, finished=time.time()))
    return status


def collect(client, dest, suite, split, *, seed=SEED, conditions=CONDITIONS, ids=None, limit=None, jobs=1,
            retry_pending=False, started=None):
    """Ask one model every selected (row, condition) of a split, at most `jobs` at a time.

    Every record that the folder already holds is checked before the first request, so a folder that
    belongs to another model, release or seed, a damaged record or an unfinished attempt stops the
    command before anything is sent. Unfinished attempts are asked again after everything else.
    Hands out no more work after two service errors.
    Returns a Counter of the statuses.
    """
    import fcntl

    need(not dest.is_symlink() and not dest.parent.is_symlink(), "unsafe collection folder")
    need(not any((dest / part).is_symlink() for part in (*CONDITIONS, "collect.lock")),
         "unsafe collection path")
    work, plan = tasks(suite, split, seed, conditions, ids, limit)
    need(work, "no matching rows")
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    started = STARTED if started is None else started

    def request(row, condition):
        messages, images = build(suite, row, condition, plan)
        return (record_path(dest, condition, row),
                binding(row, split, condition, client.model, messages, images, suite["pin"], seed), messages)

    def one(row, condition):
        path, tie, messages = request(row, condition)
        path.parent.mkdir(mode=0o700, exist_ok=True)
        status = ask(client, path, tie, messages, started, retry_pending)
        if status != "kept":
            print(split, condition, row["id"], status, flush=True)
        return status

    counts, pending, fresh, again = Counter(), set(), [], []
    with (dest / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ValueError("another collection is writing to this folder") from None
        same = {"manifest": suite["pin"], "split": split, "model": client.model, "seed": seed, "protocol": PROTOCOL}
        for path in sorted(dest.glob("*/*.json")):
            tie = load_record(path)["binding"]
            need({k: tie.get(k) for k in same} == same,
                 f"{dest.name}/{path.parent.name}/{path.name}: stored for another release, seed, model or request")
        for row, condition in work:
            if not record_path(dest, condition, row).exists():
                fresh.append((row, condition))
            elif earlier(*request(row, condition)[:2], started, retry_pending) == "kept":
                counts["kept"] += 1
            else:
                again.append((row, condition))
        items = iter(fresh + again)  # What failed before waits, so that it cannot hold up the rest again.
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            try:
                while counts["error"] < 2:
                    for item in islice(items, jobs - len(pending)):
                        pending.add(pool.submit(one, *item))
                    if not pending:
                        break
                    done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                    counts.update(future.result() for future in done)
            finally:
                for future in pending:
                    future.cancel()
                if pending and hasattr(client, "cancel"):
                    client.cancel()
    return counts


def stored(folder, suite, split, seed=SEED):
    """Read the answers of every model under <folder>/answers and check each against the release and seed.

    Returns ({label: model name}, {(label, condition, row id): finished record}).
    """
    rows = suite["rows"][split]
    plan = shuffle_plan(rows, seed)
    built, models, records = {}, {}, {}
    answers = folder / "answers"
    for dest in sorted(p for p in answers.iterdir() if p.is_dir()) if answers.is_dir() else []:
        need(not dest.is_symlink() and not answers.is_symlink(), "unsafe answers folder")
        expected = {record_path(dest, c, row): (row, c) for row in rows for c in conditions_of(row, plan)}
        for path in sorted(dest.glob("*/*.json")):
            need(path in expected, f"{dest.name}/{path.parent.name}/{path.name}: no such row and condition")
            row, condition = expected[path]
            record = load_record(path)
            model = record["binding"].get("model")
            need(models.setdefault(dest.name, model) == model, f"{dest.name}: answers of more than one model")
            if (row["id"], condition) not in built:
                built[row["id"], condition] = build(suite, row, condition, plan)
            need(record["binding"] == binding(row, split, condition, model, *built[row["id"], condition],
                                              suite["pin"], seed),
                 f"{dest.name}/{path.parent.name}/{path.name}: stored for another release, seed or request")
            if record["status"] == "pending":
                continue
            need(record["status"] in FINISHED, f"{path.parent.name}/{path.name}: malformed record")
            records[dest.name, condition, row["id"]] = record
    return models, records


def picture(suite, path):
    """The bytes of one picture of the release, checked against its name. Returns bytes."""
    raw = (suite["root"] / path).read_bytes()
    need("media/" + hashlib.sha256(raw).hexdigest() + ".png" == path, f"{path} changed")
    return raw


def packet(suite, split, row, answers):
    """What a reviewer or the viewer sees of one row, around the given answers. Returns a dict."""
    evaluation = suite["eval"][split][row["id"]]
    system = [m["content"] for m in row["messages"] if m["role"] == "system"]
    return {"id": row["id"], "system": system[0] if system else None, "question": question(row),
            "images": list(row.get("images") or []), "reference": reference(row),
            "answer_type": evaluation["answer_type"], "key_points": evaluation["key_points"],
            "must_not": evaluation.get("must_not") or [], "image_facts": evaluation.get("image_facts") or [],
            "answers": answers}


def blind(folder, suite, split, records):
    """Write one review packet per row, with its pictures, and the key that maps labels back.

    A packet shows the question, the pictures, the reference, the key points, the forbidden claims,
    the image facts and the complete answers under random labels. It names neither the model nor the
    condition, and equal answers share a label. Give reviewers the review folder only.
    Returns the number of packets.
    """
    review = folder / "review"
    need(not review.exists() and not review.is_symlink(), "review packets exist already; their labels are in use")
    texts = defaultdict(lambda: defaultdict(list))
    for (label, condition, row_id), record in sorted(records.items()):
        if record["status"] == "complete":
            texts[row_id][record["answer"]].append([label, condition])
    key = {"labels": {}, "packets": {}}
    partial = folder / "review.partial"
    shutil.rmtree(partial, ignore_errors=True)
    (partial / "media").mkdir(mode=0o700, parents=True)
    for row in suite["rows"][split]:
        if row["id"] not in texts:
            continue
        answers = {}
        for text, origin in texts[row["id"]].items():
            name = secrets.token_hex(10)
            answers[name] = text
            key["labels"][name] = {"id": row["id"], "answer_sha256": sha(text), "from": origin}
        item = packet(suite, split, row, dict(sorted(answers.items())))
        key["packets"][row["id"]] = fingerprint(item)
        atomic(partial / (file_name(row["id"]) + ".json"), item)
        for path in item["images"]:
            (partial / path).write_bytes(picture(suite, path))
    atomic(folder / "key.json", key)
    partial.rename(review)
    return len(key["packets"])


def reviewed(folder, suite, split):
    """Read the reviewers' grades-*.json files of the review folder and tie each grade to its answer.

    A grade is {"points": [true, false, ...], "violations": [numbers of forbidden claims], "note": text}
    under the answer's label. Returns {(row id, answer SHA-256): judgement}; empty before blinding.
    """
    if not (folder / "key.json").exists():
        need(not (folder / "review").exists(), "the review folder has lost its key.json; its grades cannot be used")
        return {}
    key, grades = read(folder / "key.json"), {}
    rows = {row["id"]: row for row in suite["rows"][split]}
    need(isinstance(key, dict) and isinstance(key.get("packets"), dict) and isinstance(key.get("labels"), dict)
         and set(key["packets"]) <= set(rows)
         and all(isinstance(e, dict) and e.get("id") in key["packets"] and isinstance(e.get("answer_sha256"), str)
                 for e in key["labels"].values()), "key.json: not the key of these review packets")
    for row_id, digest in key["packets"].items():
        item = read(folder / "review" / (file_name(row_id) + ".json"))
        need(fingerprint(item) == digest and item == packet(suite, split, rows[row_id], item["answers"]),
             f"changed review packet for {row_id}")
    for path in sorted((folder / "review").glob("grades-*.json")):
        content = read(path)
        need(isinstance(content, dict), f"{path.name}: expected labels mapped to grades")
        for label, grade in content.items():
            entry = key["labels"].get(label)
            need(entry, f"{path.name}: unknown label {label}")
            value = grading.judgement(grade, suite["eval"][split][entry["id"]])
            need(value is not None, f"{path.name}: malformed grade for {label}")
            slot = entry["id"], entry["answer_sha256"]
            need(grades.setdefault(slot, value) == value, f"{path.name}: reviewers disagree on {label}")
    return grades


def judge_path(folder, row, text):
    """Where the judge's reply about one answer text is stored. Returns a path."""
    return folder / "judge" / f"{file_name(row['id'])}--{sha(text)[:16]}.json"


def judge_binding(row, evaluation, text, model=None):
    """The judge request for one answer and what its stored reply is tied to. Returns (messages, dict)."""
    messages = grading.judge_messages(question(row), reference(row), evaluation, text)
    tie = {"id": row["id"], "answer_sha256": sha(text), "prompt_sha256": fingerprint(messages)}
    return messages, dict(tie, judge=model) if model else tie


def judge(client, folder, suite, split, records):
    """Ask a judge model once per distinct complete points or abstention answer.

    The request holds the question, the reference, the key and the answer; it names no model and no
    condition. A reply that is not the strict JSON object is stored as "not judged".
    Returns a Counter of "judged", "not judged", "kept" and "error".
    """
    rows = {row["id"]: row for row in suite["rows"][split]}
    (folder / "judge").mkdir(mode=0o700, exist_ok=True)
    counts, seen = Counter(), set()
    for (_, _, row_id), record in sorted(records.items()):
        evaluation = suite["eval"][split][row_id]
        if record["status"] != "complete" or evaluation["answer_type"] not in ("points", "abstain"):
            continue
        row, text = rows[row_id], record["answer"]
        path = judge_path(folder, row, text)
        if path in seen:
            continue
        seen.add(path)
        messages, tie = judge_binding(row, evaluation, text, client.model)
        previous = load_record(path) if path.exists() else {}
        if previous.get("binding") == tie and saved_judgement(previous, evaluation) is not None:
            counts["kept"] += 1
            continue
        try:
            reply, stats = client.request(messages, None, JUDGE_LIMIT, now() + JUDGE_DEADLINE)
        except (TimeoutError, ServiceError, OSError, http.client.HTTPException):
            counts["error"] += 1
            if counts["error"] > 1:
                break
            continue
        said = reply.get("content") if isinstance(reply.get("content"), str) else ""
        value = grading.read_judge(said, evaluation) if stats.get("finish") == "stop" else None
        status = "judged" if value else "not judged"
        atomic(path, {"binding": tie, "status": status, "judgement": value, "reply": said})
        counts[status] += 1
    return counts


def saved_judgement(item, evaluation):
    """Return the original strict judge response when it agrees with the stored grade, else None."""
    reply = item.get("reply")
    if item.get("status") != "judged" or not isinstance(reply, str):
        return None
    parsed = grading.read_judge(reply, evaluation)
    return parsed if parsed == grading.judgement(item.get("judgement"), evaluation) else None


def judged(folder, suite, split):
    """Read the stored judge replies and validate them again.

    Returns {(row id, answer SHA-256): (judgement, SHA-256 of the judge request)}; score() uses a
    judgement only while that request is still the one the release and the answer give.
    """
    evals, result = suite["eval"][split], {}
    for path in sorted((folder / "judge").glob("*.json")) if (folder / "judge").is_dir() else []:
        item = load_record(path)
        tie = item["binding"]
        need(all(isinstance(tie.get(k), str) for k in ("id", "answer_sha256", "prompt_sha256")),
             f"judge/{path.name}: not a judge reply of this benchmark")
        evaluation = evals.get(tie["id"])
        if not evaluation or evaluation["answer_type"] not in ("points", "abstain"):
            continue
        value = saved_judgement(item, evaluation)
        if value is not None:
            result[tie["id"], tie["answer_sha256"]] = value, tie["prompt_sha256"]
    return result


def score(folder, suite, split, *, seed=SEED, run_code=False, timeout=20.0, share=None, dry_run=False):
    """Grade every stored answer of a split and write scores.csv, summary.json and results.html into `folder`.

    A reviewer's grade wins over the judge's. Returns the summary.
    """
    models, records = stored(folder, suite, split, seed)
    need(models, "no answers to score")
    human, machine = reviewed(folder, suite, split), judged(folder, suite, split)
    rows = suite["rows"][split]
    plan = shuffle_plan(rows, seed)
    checked, results, cases = {}, [], []
    for row in rows:
        evaluation = suite["eval"][split][row["id"]]
        meta = row.get("meta") or {}
        has_image = bool(row.get("images"))
        tags = {
            "id": row["id"], "split": split, "split_group": group(row), "track": row["track"],
            "task_type": row["task_type"], "domain": row["domain"], "eval_kind": meta.get("eval_kind", ""),
            "answer_type": evaluation["answer_type"], "has_image": "yes" if has_image else "no",
            "needs_image": ("yes" if evaluation.get("needs_image") else "no") if has_image else "-",
            "image_kinds": "+".join(meta.get("image_kinds") or []) or "-",
        }
        case = packet(suite, split, row, [])
        cases.append(case)
        for label in models:
            for condition in conditions_of(row, plan):
                record = records.get((label, condition, row["id"]))
                result = dict(tags, model=label, condition=condition, judged_by="", detail="")
                if record is None:
                    results.append(dict(result, status="missing", auto="", key_points="", must_not="",
                                        verdict="missing", basis=""))
                    continue
                answer, judgement = record["answer"], None
                auto = {"result": "none", "detail": ""}
                if record["status"] == "complete":
                    slot = row["id"], sha(answer)
                    if slot not in checked:
                        checked[slot] = grading.automatic(answer, evaluation, question=question(row),
                                                          run_code=run_code, timeout=timeout)
                    auto = checked[slot]
                    prompt = judge_binding(row, evaluation, answer)[1]["prompt_sha256"]
                    if slot in human:
                        judgement, result["judged_by"] = human[slot], "review"
                    elif slot in machine and machine[slot][1] == prompt:
                        judgement, result["judged_by"] = machine[slot][0], "judge"
                result.update(grading.verdict(record["status"], auto["result"], judgement, evaluation, share),
                              status=record["status"],
                              detail=json.dumps(auto["detail"], ensure_ascii=False) if auto["detail"] else "")
                results.append(result)
                case["answers"].append({k: result[k] for k in (
                    "model", "condition", "status", "auto", "key_points", "must_not", "verdict", "basis",
                    "judged_by", "detail")} | {"answer": answer, "images": record["binding"]["images"]})
    pictures = {path: "data:image/png;base64," + base64.b64encode(picture(suite, path)).decode("ascii")
                for path in sorted({p for row in rows for p in row.get("images") or []})}
    info = {"dry_run": dry_run, "manifest": suite["pin"], "split": split, "seed": seed, "protocol": PROTOCOL,
            "models": models, "code_was_run": run_code,
            "key_point_rule": "all but one, at least two thirds" if share is None else f"share {share}"}
    return vision_report.write(folder, results, cases, pictures, info, seed)


class Echo:
    """Built-in stand-in for a model or a judge in the dry run. It answers from a table and asks nothing."""

    def __init__(self, name, table):
        self.model, self.table = name, table

    def request(self, messages, tools, limit, end):
        """Look the request up in the table. Returns (message, statistics) as bench.Client.request does."""
        text = self.table.get(fingerprint(messages))
        if text is None:
            raise ServiceError("the echo client has no answer for this request")
        return ({"role": "assistant", "content": text},
                {"finish": "stop", "generated": len(text.split()), "input": 0, "seconds": 0.0})


NO_PICTURE = "The picture this question refers to is missing or does not match, so I cannot read the answer from it."
UNSURE = "I am not sure."


def dry_run(suite, run, *, seed=SEED, run_code=False):
    """Run collect, judge, blind and score with echo clients, so the report format can be seen offline.

    "echo-reference" gives the reference answer, except that it declines when a row that needs its
    picture is asked without it. "echo-wrong" gives an empty or a wrong answer in turn. The echo judge
    accepts the reference text and rejects everything else. Returns {split: summary}.
    """
    need(not run.exists(), f"{run} exists already")
    run.mkdir(mode=0o700, parents=True)
    # Written first, so that an interrupted dry run cannot pass for a trial either.
    atomic(run / "DRY-RUN.json", {"dry_run": True, "manifest": suite["pin"],
                                  "note": "No model was asked. These files only show the format."})
    summaries = {}
    for split in HELD_OUT:
        folder = run / split
        good, bad, verdicts = {}, {}, {}
        work, plan = tasks(suite, split, seed)
        for n, (row, condition) in enumerate(work):
            evaluation = suite["eval"][split][row["id"]]
            messages, _ = build(suite, row, condition, plan)
            blind_to_it = condition != "full" and evaluation.get("needs_image")
            good[fingerprint(messages)] = NO_PICTURE if blind_to_it else reference(row)
            bad[fingerprint(messages)] = UNSURE if n % 2 else ""
            for text in (reference(row), NO_PICTURE, UNSURE):
                prompt = grading.judge_messages(question(row), reference(row), evaluation, text)
                verdicts[fingerprint(prompt)] = json.dumps(
                    {"points": [text == reference(row)] * len(evaluation["key_points"]), "violations": []})
        for name, table in (("echo-reference", good), ("echo-wrong", bad)):
            collect(Echo("dry-run/" + name, table), folder / "answers" / name, suite, split, seed=seed)
        _, records = stored(folder, suite, split, seed)
        judge(Echo("dry-run/echo-judge", verdicts), folder, suite, split, records)
        blind(folder, suite, split, records)
        summaries[split] = score(folder, suite, split, seed=seed, run_code=run_code, dry_run=True)
    return summaries


def headline(summary):
    """The few numbers of a summary worth printing. Returns a dict."""
    lines = {}
    for model, conditions in summary["rates"].items():
        lines[model] = {c: {k: b["overall"][k] for k in ("rows", "passed", "row_rate", "group_rate", "auto_only",
                                                         "not_graded", "missing")}
                        for c, b in conditions.items()}
        lines[model]["visual_gain"] = summary["visual"][model]["images"]["visual_gain"]["row_difference"]
        lines[model]["grounding"] = summary["visual"][model]["images"]["grounding"]["row_difference"]
    return {"dry_run": summary["dry_run"], "split": summary["split"], "complete": summary["complete"], "models": lines}


def label_name(value):
    """Check a model label of the command line. Returns it; raises argparse.ArgumentTypeError."""
    if not SAFE.fullmatch(value) or len(value) > 48:
        raise argparse.ArgumentTypeError("use a short name of letters, digits, dots and dashes")
    return value


def parser():
    """The command line. Returns an argparse parser; it has no option that takes a key."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["check", "dry-run", "collect", "blind", "judge", "score"])
    p.add_argument("--dataset", type=Path, required=True, help="release folder, outside the checkout")
    p.add_argument("--sha256", required=True, help="reviewed SHA-256 of manifest.json")
    p.add_argument("--run", type=run_name, help="trial name")
    p.add_argument("--runs", type=Path, help="folder that holds the trials (default: vision/ in the private workspace)")
    p.add_argument("--split", choices=HELD_OUT, default="test")
    p.add_argument("--seed", type=int, default=SEED, help="fixes the pictures of the shuffled condition")
    p.add_argument("--model", type=label_name, help="short name of the model in folders and reports")
    p.add_argument("--base-url", help="OpenAI-compatible endpoint, such as https://host/v1")
    p.add_argument("--model-name", help="model ID that the endpoint serves")
    p.add_argument("--key-fd", type=int, default=0,
                   help="descriptor to read the API key from (default: standard input)")
    p.add_argument("--port", type=int, help="loopback port of a pinned host")
    p.add_argument("--ids", nargs="+", help="only these row ids")
    p.add_argument("--limit", type=int, help="only the first rows of the selection")
    p.add_argument("--jobs", type=int, default=1, help="requests in flight")
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--retry-pending", action="store_true",
                   help="ask again where an earlier process left an unfinished attempt")
    p.add_argument("--run-code", action="store_true", help="run model-written Python against the hidden tests")
    p.add_argument("--code-timeout", type=float, default=20.0)
    p.add_argument("--key-point-share", type=float, help="share of key points that must hold (default: all but one)")
    return p


def client_for(args, p):
    """The model client that the command line asks for. Returns an object with `model` and `request`."""
    if args.base_url or args.model_name:
        if not (args.base_url and args.model_name) or args.port is not None:
            p.error("an endpoint needs --base-url and --model-name, and no --port")
        client = Endpoint(args.base_url, args.model_name, read_key(args.key_fd))
    else:
        if args.action != "collect" or args.model not in MODELS or set(HOSTS) != set(MODELS):
            p.error("give --base-url and --model-name, or use --model flash|flash-sft with XIAOBOTS_FLASH_RUN set")
        if socket.gethostname().split(".")[0] != os.getenv("XIAOBOTS_BENCHMARK_HOST"):
            p.error("pin this host in XIAOBOTS_BENCHMARK_HOST")
        client = Client(args.model, read_key(args.key_fd, 24), verify_stream_model=True)
        if args.port is not None:
            if not 1 <= args.port <= 65535:
                p.error("invalid loopback port")
            client.port = args.port
    client.catalog()
    return client


def main(argv=None):
    """Run one command of the command line. Returns nothing; exits non-zero after a service error."""
    os.umask(0o077)
    p = parser()
    args = p.parse_args(argv)
    if not 1 <= args.jobs <= 16 or (args.limit is not None and args.limit < 1):
        p.error("invalid --jobs or --limit")
    if args.key_point_share is not None and not 0 < args.key_point_share <= 1:
        p.error("--key-point-share is a fraction above 0, up to 1")
    suite = load(args.dataset, args.sha256)
    if args.action == "check":
        report = check(suite, args.seed, args.run_code)
        print(json.dumps(report, indent=2))
        if any(counts["reference_fails_own_check"] for counts in report.values()):
            sys.exit("Vision benchmark failed: a reference answer fails its own automatic check")
        if any(counts["hidden_tests_pass_without_an_answer"] for counts in report.values()):
            sys.exit("Vision benchmark failed: hidden tests pass for a function that does nothing")
        return
    if args.action == "dry-run":
        runs = args.runs or Path(tempfile.mkdtemp(prefix="vision-dry-run-"))
    else:
        runs = args.runs or ROOT / "vision"
        if not args.run:
            p.error("specify --run")
    run = runs.resolve() / (args.run or "dry-run")
    if run.is_relative_to(REPO) or run.is_relative_to(suite["root"]) or suite["root"].is_relative_to(run):
        p.error("keep the results outside the checkout and apart from the release")
    need(not run.is_symlink() and not runs.is_symlink(), "unsafe run folder")
    if args.action == "dry-run":
        runs.mkdir(parents=True, exist_ok=True)
        for split, summary in dry_run(suite, run, seed=args.seed, run_code=args.run_code).items():
            print("DRY RUN, no model was asked:", json.dumps(headline(summary), indent=2))
        print("DRY RUN output, for looking at the format only:", run)
        return
    need(not (run / "DRY-RUN.json").exists(), "this folder holds a dry run")
    folder = run / args.split
    need(not folder.is_symlink(), "unsafe split folder")
    if args.action == "collect":
        if not args.model:
            p.error("specify --model")
        client = client_for(args, p)
        counts = collect(client, folder / "answers" / args.model, suite, args.split, seed=args.seed,
                         conditions=args.conditions, ids=args.ids, limit=args.limit, jobs=args.jobs,
                         retry_pending=args.retry_pending)
        print(json.dumps(dict(sorted(counts.items()))))
        if counts["error"]:
            sys.exit(1)
        return
    need(folder.is_dir(), f"no answers for the {args.split} split in this run")
    if args.action == "score":
        summary = score(folder, suite, args.split, seed=args.seed, run_code=args.run_code,
                        timeout=args.code_timeout, share=args.key_point_share)
        print(json.dumps(headline(summary), indent=2))
        print(folder / "results.html")
        return
    _, records = stored(folder, suite, args.split, args.seed)
    if args.action == "blind":
        print(blind(folder, suite, args.split, records), "review packets in", folder / "review")
    else:
        counts = judge(client_for(args, p), folder, suite, args.split, records)
        print(json.dumps(dict(sorted(counts.items()))))
        if counts["error"]:
            sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except ImportError as exc:
        sys.exit(f"Vision benchmark failed: the release reader or one of its packages is missing ({exc})")
    except (KeyError, ValueError, OSError, ServiceError) as exc:
        sys.exit(f"Vision benchmark failed: {exc}")
