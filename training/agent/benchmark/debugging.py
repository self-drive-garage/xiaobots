"""Prepare, run and report a private multi-turn debugging evaluation. See interactive/README.md."""
import argparse
from collections import Counter
import fcntl
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re

from bench import atomic, atomic_text
from interactive import debug_report, examples, loop, sandbox
from paths import CODE, REPO
from vision import Endpoint, need, read, read_key, unique_keys

DOMAINS = ("world-model", "learning", "perception-estimation", "control-evaluation")
CODE_FILES = ("debugging.py", "bench.py", "review.py", "vision.py", "interactive/loop.py",
              "interactive/sandbox.py", "interactive/debug_report.py", "interactive/examples.py")
NAME = re.compile(r"[a-z][a-z0-9-]{0,62}")


def digest(path):
    need(not path.is_symlink() and path.is_file(), f"unsafe or missing file {path.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def outside(path):
    path = Path(path).expanduser().absolute()
    need(not path.is_symlink() and not path.resolve().is_relative_to(REPO), "use a private path outside the checkout")
    return path.resolve()


def bind(path, value):
    if path.exists() or path.is_symlink():
        need(read(path) == value, f"changed {path.name}")
    else:
        atomic(path, value)


def validate(cases):
    need(isinstance(cases, list) and len(cases) == 8, "expected eight cases")
    for c in cases:
        need(isinstance(c, dict) and set(c) == {"id", "domain", "task", "files", "public", "hidden", "reference"}
             and isinstance(c["files"], dict) and set(c["files"]) == {"solution.py", "interface.md", "incident.csv"},
             "invalid case schema")
        strings = [v for k, v in c.items() if k != "files"] + list(c["files"].values())
        need(all(isinstance(v, str) and v.strip() and "\0" not in v for v in strings), "invalid case field")
        need(NAME.fullmatch(c["id"]) and len(c["task"].encode()) <= 4096
             and all(len(src.encode()) <= loop.LIMITS["source_bytes"]
                     for src in (c["files"]["solution.py"], c["reference"])), "invalid case ID, task or source")
        visible = "\n".join([c["task"], *c["files"].values(), c["public"]])
        need(c["hidden"] not in visible and c["reference"] not in visible, "case exposes private checks or solution")
    need(len({c["id"] for c in cases}) == 8 and Counter(c["domain"] for c in cases) == {d: 2 for d in DOMAINS},
         "expected distinct IDs and two cases per domain")


def inputs(source, sha256, image, models):
    if source is None:
        need(sha256 is None, "use --sha256 only with a private suite")
        cases = examples.cases()
    else:
        raw = outside(source).read_bytes()
        need(hashlib.sha256(raw).hexdigest() == sha256, "private suite digest mismatch")
        cases = json.loads(raw.decode(), object_pairs_hook=unique_keys)
    validate(cases)
    need(re.fullmatch("sha256:[0-9a-f]{64}", image), "provide a local grading image by full ID")
    need(models and models[0][0] == "base" and all(NAME.fullmatch(k) and v.strip() for k, v in models)
         and len(dict(models)) == len(models) == len({v for k, v in models}), "use unique labels and IDs, base first")
    plan = dict(protocol="marine-interactive-v1", models=models, image=image, source=source, sha256=sha256,
                cases={c["id"]: loop.fingerprint(c) for c in cases}, limits=loop.LIMITS, tools=loop.TOOLS,
                decoding=dict(temperature=0, top_p=1, reasoning_effort="low"),
                code={name: digest(CODE / name) for name in CODE_FILES})
    return plan, cases


def preflight(out, plan, cases, runner):
    """Grade known bad and fixed versions before the first model request."""
    path = out / "preflight.json"
    checks = []
    for c in cases:
        for fixed in (False, True):
            src = c["reference"] if fixed else c["files"]["solution.py"]
            for section in ("public", "hidden"):
                hidden = section == "hidden"
                result = runner({"solution.py": src}, c[section], hidden=hidden)
                need(result["status"] == ("pass" if fixed else "fail") and result["passed"] is fixed
                     and (not hidden or not result["output"]), f"unexpected {section} result for {c['id']}")
                checks.append([c["id"], fixed, section, result["status"]])
    bind(path, dict(plan=loop.fingerprint(plan), checks=checks))


def check_ready(out, plan, cases):
    expected = [[c["id"], fixed, section, "pass" if fixed else "fail"]
                for c in cases for fixed in (False, True) for section in ("public", "hidden")]
    need(read(out / "preflight.json") == dict(plan=loop.fingerprint(plan), checks=expected),
         "missing or changed preflight")


def participant(out, plan, cases, label, connect=None, runner=None):
    models = dict(plan["models"])
    need(label in models, "unknown participant")
    identity = dict(label=label, model=models[label], plan=loop.fingerprint(plan))
    folder = out / label
    need(not folder.is_symlink(), "unsafe participant folder")
    if connect:
        folder.mkdir(exist_ok=True)
    receipt = folder / "completed.json"
    closed = receipt.is_file()
    client = None
    rows = {}
    hashes = {}
    for case in cases:
        key = case["id"]
        path = folder / (key + ".session.json")
        score = folder / (key + ".score.json")
        if not score.exists():
            need(connect and not closed, f"missing attempt for {label}/{key}")
            if client is None:
                client = connect(models[label])
                loop.probe(client)
            row = loop.episode(client, case, path, identity, runner)
            bind(score, dict(session=digest(path), metrics=row))
        state = read(path)
        need(state["binding"] == dict(identity=identity, fixture=loop.fingerprint(case))
             and state["status"] != "active", "wrong or unfinished session")
        rows[key] = loop.metrics(case, state)
        need(read(score) == dict(session=digest(path), metrics=rows[key]), "changed score or transcript")
        hashes[key] = digest(score)
    need(connect or closed, "missing completion receipt")
    bind(receipt, dict(identity=identity, scores=hashes))
    return rows


def report(out, plan, cases):
    labels = list(dict(plan["models"]))
    rows = {label: participant(out, plan, cases, label) for label in labels}
    data = debug_report.summarize(rows, cases, labels)
    data.update(plan=loop.fingerprint(plan), examples=plan["source"] is None, model_ids=dict(plan["models"]))
    bind(out / "report.json", data)
    path = out / "report.md"
    text = debug_report.markdown(data)
    need(not path.is_symlink() and (not path.exists() or path.read_text(encoding="utf-8") == text),
         "refusing to overwrite a different report")
    if not path.exists():
        with atomic_text(path) as stream:
            stream.write(text)
    print(path)


def execute(args, out):
    if args.action == "prepare":
        source = str(outside(args.suite)) if args.suite else None
        plan, cases = inputs(source, args.sha256, args.image, args.model)
        bind(out / "plan.json", plan)
        if not (out / "preflight.json").exists():
            preflight(out, plan, cases, partial(sandbox.run_tests, image=plan["image"], sudo=args.sudo))
        check_ready(out, plan, cases)
        print("Verified all eight cases against both suites.")
        return
    saved = read(out / "plan.json")
    plan, cases = inputs(saved["source"], saved["sha256"], saved["image"], saved["models"])
    need(plan == saved, "experiment inputs changed")
    check_ready(out, plan, cases)
    if args.action == "report":
        report(out, plan, cases)
        return

    def connect(model):
        need(1 <= args.port <= 65535, "invalid loopback port")
        client = Endpoint(f"http://127.0.0.1:{args.port}/v1", model, read_key(args.key_fd))
        client.verify_stream_model = True
        client.catalog()
        return client

    runner = partial(sandbox.run_tests, image=plan["image"], sudo=args.sudo)
    participant(out, plan, cases, args.label, connect, runner)
    print(f"Completed {args.label}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("prepare", help="freeze inputs and run isolated reference checks")
    source = prepare.add_mutually_exclusive_group(required=True)
    source.add_argument("--examples", action="store_true")
    source.add_argument("--suite", type=Path, help="trusted private JSON file")
    prepare.add_argument("--sha256", help="required digest of the private suite")
    prepare.add_argument("--image", required=True)
    prepare.add_argument("--model", nargs=2, metavar=("LABEL", "SERVED_ID"), action="append", required=True)
    collect = actions.add_parser("collect", help="collect one model from its loopback endpoint")
    collect.add_argument("--port", type=int, required=True)
    collect.add_argument("--label", required=True)
    collect.add_argument("--key-fd", default=0, type=int)
    summarize = actions.add_parser("report", help="verify the full cohort and produce paired comparisons")
    for action in (prepare, collect, summarize):
        action.add_argument("--run", type=Path, required=True)
    for action in (prepare, collect):
        action.add_argument("--sudo", action="store_true", help="use sudo -n for Docker")
    args = parser.parse_args(argv)
    out = outside(args.run)
    if args.action == "prepare":
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
    need(out.is_dir() and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077,
         "use a private run directory owned by the caller")
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, out)
    finally:
        os.close(fd)


if __name__ == "__main__":
    os.umask(0o077)
    main()
