"""Run each candidate program in a fresh, resource-limited, offline CPU container."""

import argparse
import json
import os
import socket
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import CONTRACT_COUNT, DEFAULT_RUN, HOSTS, ROOT, run_name

IMAGE = "python@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d"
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


def check(task):
    key, answer = task
    name = "robotics-code-" + uuid.uuid4().hex
    try:
        result = subprocess.run(
            command(key, name), input=answer.encode(), capture_output=True, check=False, timeout=30
        )
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False, timeout=15)
        return key, {"status": "review", "reason": "container timeout"}
    if result.returncode in (-9, 124, 137):
        return key, {"status": "fail", "reason": "resource limit"}
    if result.returncode or len(result.stdout) > 8192:
        raise RuntimeError(f"Invalid container result for {key}, exit code {result.returncode}")
    obj = json.loads(result.stdout)
    if obj.get("id") != key or obj.get("status") not in ("pass", "fail", "review"):
        raise ValueError(f"Invalid checker response for {key}")
    return key, obj


def calibrated(folder, keys):
    path = folder / "reference-code.json"
    if not path.is_file() or path.is_symlink():
        return False
    checks = json.loads(path.read_text())
    return checks.keys() == keys and all(item.get("status") == "pass" for item in checks.values())


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=["reference", *HOSTS])
    parser.add_argument("--run", default=DEFAULT_RUN, type=run_name)
    args = parser.parse_args()
    if socket.gethostname().split(".")[0] != os.environ.get("XIAOBOTS_BENCHMARK_HOST"):
        parser.error("set XIAOBOTS_BENCHMARK_HOST to the approved evaluator's short hostname")
    if not CHECKER.is_file() or CHECKER.resolve() != CHECKER or "," in str(CHECKER):
        parser.error("expected an ordinary private checker at knowledge/check.py")
    keys = json.loads((ROOT / "knowledge/contracts.json").read_text()).keys()
    if len(keys) != CONTRACT_COUNT or not all(k.isdecimal() for k in keys):
        parser.error("invalid task IDs in the checker contracts")
    folder = ROOT / "runs" / args.run
    output = folder / f"{args.label}-code.json"
    if any(p.is_symlink() for p in [folder.parent, folder, folder / args.label, output]):
        parser.error("refusing symlinked results")
    if args.label == "reference":
        answers = json.load(sys.stdin)
        if answers.keys() != keys:
            parser.error("reference answers do not match the checker contracts")
        folder.mkdir(parents=True, exist_ok=True)
    else:
        if not calibrated(folder, keys):
            parser.error("run a successful reference calibration for this run first")
        answers = {}
        for key in keys:
            task = f"knowledge-{key}"
            row = json.loads((folder / args.label / f"{task}.json").read_text())
            if row["id"] != task or row["model"] != HOSTS[args.label][1]:
                parser.error(f"unexpected result for {task}")
            if row["status"] == "complete":
                answers[key] = row["answer"]
    with ThreadPoolExecutor(4) as pool:
        results = dict(pool.map(check, answers.items()))
    for key in keys:
        results.setdefault(key, {"status": "no_answer"})
    temp = folder / f".{uuid.uuid4().hex}.tmp"
    with temp.open("x") as stream:
        json.dump(results, stream, sort_keys=True, indent=2)
        stream.write("\n")
    temp.replace(output)
    passed = sum(result["status"] == "pass" for result in results.values())
    print(args.label, passed, "of", len(results), "passed")
    if args.label == "reference" and passed != len(results):
        sys.exit("Reference calibration failed")


if __name__ == "__main__":
    main()
