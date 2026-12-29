"""Run each candidate program in a fresh, resource-limited, offline CPU container."""

import argparse
import json
import os
import selectors
import signal
import socket
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import CONTRACT_COUNT, DEFAULT_RUN, FINAL_STATES, HOSTS, ROOT, atomic_text, run_name, sha
from code_checks import (
    IMAGE, calibration, candidate, checked_result, configuration, fingerprint, submission,
    protect_blinded, valid_result,
)

OUTPUT_LIMIT = 8192
CHECKER = ROOT / "knowledge/check.py"


def command(key, name):
    return [
        "docker",
        "run",
        "--pull=never",
        "--name",
        name,
        "--rm",
        "-i",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--pids-limit=16",
        "--memory=128m",
        "--memory-swap=128m",
        "--cpus=1",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--ulimit",
        "cpu=4:5",
        "--ulimit",
        "nofile=32:32",
        "--ulimit",
        "core=0",
        "--mount",
        f"type=bind,src={CHECKER},dst=/check.py,readonly",
        IMAGE,
        "timeout",
        "8s",
        "python3",
        "-I",
        "-B",
        "/check.py",
        key,
    ]


def bounded_run(cmd, data, timeout=30):
    """Pump all pipes together so a blocked writer cannot hide excess output."""
    end = time.monotonic() + timeout
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
    ) as proc, selectors.DefaultSelector() as selector:
        output = bytearray()
        remaining = memoryview(data)
        try:
            for stream in (proc.stdout, proc.stderr):
                selector.register(stream, selectors.EVENT_READ)
            selector.register(proc.stdin, selectors.EVENT_WRITE)
            stderr_size = 0
            while selector.get_map():
                left = end - time.monotonic()
                if left <= 0:
                    raise TimeoutError("container timeout")
                for ready, _ in selector.select(left):
                    stream = ready.fileobj
                    if stream is proc.stdin:
                        try:
                            remaining = remaining[os.write(ready.fd, remaining[:512]):]
                        except BrokenPipeError:
                            remaining = b""
                        if not remaining:
                            selector.unregister(stream)
                            stream.close()
                        continue
                    chunk = os.read(ready.fd, 4096)
                    if not chunk:
                        selector.unregister(stream)
                    elif stream is proc.stdout:
                        output.extend(chunk)
                    else:
                        stderr_size += len(chunk)
                    if len(output) > OUTPUT_LIMIT or stderr_size > OUTPUT_LIMIT:
                        raise OverflowError("container output limit")
            return proc.wait(timeout=max(0, end - time.monotonic())), output
        finally:
            if proc.poll() is None:
                proc.kill()


def check(task):
    key, answer = task
    name = "robotics-code-" + uuid.uuid4().hex

    def review(reason):
        return key, {"id": key, "status": "review", "reason": reason}

    try:
        data = answer.encode()
    except (AttributeError, UnicodeEncodeError):
        return review("invalid submission encoding")
    try:
        code, output = bounded_run(command(key, name), data)
    except (OSError, OverflowError, subprocess.SubprocessError) as exc:
        # Do not include stderr or exception text in the packet.
        reason = "container error"
        if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
            reason = "container timeout"
        elif isinstance(exc, OverflowError):
            reason = "container output limit"
        try:
            subprocess.run(
                ["docker", "rm", "-f", name],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=True,
            )
        except (OSError, subprocess.SubprocessError):
            reason += " (cleanup unconfirmed)"
        return review(reason)
    if code in (-signal.SIGKILL, -signal.SIGXCPU, 124, 137, 128 + signal.SIGXCPU):
        return key, {"id": key, "status": "fail", "reason": "resource limit"}
    if code:
        return review(f"container exit {code}")
    try:
        obj = json.loads(output)
    except (ValueError, RecursionError):
        return review("malformed checker response")
    if not valid_result(key, obj) or obj.keys() - {
        "id", "status", "reason", "multiple_blocks", "errors", "total", "passed"
    } or any(type(obj[k]) is not int for k in ("total", "passed") if k in obj):
        return review("invalid checker result")
    return key, obj


FORMAT_ERRORS = {"ValueError", "SyntaxError", "IndentationError", "TabError", "missing-interface"}


def evaluate(folder, label, contracts, config, source, confirm=()):
    keys = contracts.keys()
    answers = {}
    inputs = {}
    summary = {"configuration": config, "inputs": inputs}
    if confirm and (label == "reference" or not set(confirm) <= keys):
        raise ValueError("Confirm only existing candidate tasks")
    if label == "reference":
        answers = source["answers"]
        if answers.keys() != keys:
            raise ValueError("reference answers do not match the checker contracts")
        summary["dataset"] = source["dataset"]
        inputs.update({k: sha(a) for k, a in answers.items()})
    else:
        reference = calibration(folder, config, keys)
        summary.update(model=HOSTS[label][1], calibration_sha256=fingerprint(reference))
        if confirm:
            prior = candidate(folder, label, reference)
            results = prior["results"]
        for key in keys:
            task = f"knowledge-{key}"
            path = folder / label / f"{task}.json"
            if path.is_symlink() or path.parent.is_symlink():
                raise ValueError(f"Unsafe submission path: {path}")
            row = json.loads(path.read_text())
            if row["id"] != task or row["model"] != HOSTS[label][1]:
                raise ValueError(f"unexpected result for {task}")
            if row["status"] not in FINAL_STATES:
                raise ValueError(f"Unresolved response for {task}")
            inputs[key] = submission(row)
            if confirm:
                current = checked_result(prior, reference, key, row)
                if key in confirm:
                    if (
                        current["status"] != "review" or current.get("reason") not in FORMAT_ERRORS
                        or current.get("passed") != 0 or "total" not in current
                    ):
                        raise ValueError(f"Cannot confirm a candidate format failure for {task}")
                    results[key] = {
                        "id": key, "status": "fail", "total": current["total"], "passed": 0,
                        "reason": "confirmed candidate format failure", "review": current,
                    }
            elif row["status"] == "complete":
                answers[key] = row["answer"]
    if not confirm:
        with ThreadPoolExecutor(4) as pool:
            results = dict(pool.map(check, answers.items()))
    for key in keys:
        results.setdefault(key, {"id": key, "status": "no_answer"})
    if config != configuration(folder, contracts, CHECKER):
        raise ValueError("Checker changed during evaluation")
    summary["results"] = results
    protect_blinded(folder, label, summary)
    with atomic_text(folder / f"{label}-code.json") as stream:
        json.dump(summary, stream, sort_keys=True, indent=2)
        stream.write("\n")
    return results


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=["reference", *HOSTS])
    parser.add_argument("--run", default=DEFAULT_RUN, type=run_name)
    parser.add_argument(
        "--confirm-failure", default=[], nargs="+", metavar="ID",
        help="Confirm reviewed candidate syntax or interface failures without executing code",
    )
    args = parser.parse_args()
    if socket.gethostname().split(".")[0] != os.environ.get("XIAOBOTS_BENCHMARK_HOST"):
        parser.error("set XIAOBOTS_BENCHMARK_HOST to the approved evaluator's short hostname")
    if not CHECKER.is_file() or CHECKER.resolve() != CHECKER or "," in str(CHECKER):
        parser.error("expected an ordinary private checker at knowledge/check.py")
    contracts = json.loads((ROOT / "knowledge/contracts.json").read_text())
    if len(contracts) != CONTRACT_COUNT or not all(k.isdecimal() for k in contracts):
        parser.error("invalid task IDs in the checker contracts")
    folder = ROOT / "runs" / args.run
    output = folder / f"{args.label}-code.json"
    if any(p.is_symlink() for p in [folder.parent, folder, folder / args.label, output]):
        parser.error("refusing symlinked results")
    source = None
    if args.label == "reference":
        if args.confirm_failure:
            parser.error("Cannot manually adjudicate reference answers")
        source = json.load(sys.stdin)
        folder.mkdir(parents=True, exist_ok=True)
    try:
        config = configuration(folder, contracts, CHECKER)
        results = evaluate(folder, args.label, contracts, config, source, args.confirm_failure)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    passed = sum(result["status"] == "pass" for result in results.values())
    print(args.label, passed, "of", len(results), "passed")
    if args.label == "reference" and passed != len(results):
        sys.exit("Reference calibration failed")
    if any(result["status"] == "review" for result in results.values()):
        sys.exit("Unresolved executable checks. Inspect the saved results before grading.")


if __name__ == "__main__":
    main()
