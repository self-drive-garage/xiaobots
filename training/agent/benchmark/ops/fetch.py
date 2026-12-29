"""Stage a trial privately and reject changed first attempts before installing any files."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import CONTRACT_COUNT, DEFAULT_RUN, FINAL_STATES, HOSTS, ROOT, run_name
from code_checks import protect_blinded, submission, valid_result

RESPONSE_STATES = FINAL_STATES | {"error"}


def is_retry(previous, current):
    history = current.get("prior_errors", [])
    prior = previous.copy()
    prefix = prior.pop("prior_errors", []) + [prior]
    return (
        previous["status"] == "error"
        and current.get("status") in RESPONSE_STATES
        and history[:len(prefix)] == prefix
        and all(
            row["status"] == "error"
            and all(row.get(k) == current.get(k) for k in (
                "id", "model", "prompt_sha256", "files_sha256"
            ))
            for row in history
        )
    )


def install(stage, run):
    updates = []
    for path in sorted(stage.rglob("*")):
        relative = path.relative_to(stage)
        dest = run / relative
        if path.is_symlink() or dest.is_symlink() or dest.parent.is_symlink():
            raise ValueError(f"Unsafe link in {relative}")
        if path.is_dir() and str(relative) in HOSTS:
            continue
        item = json.loads(path.read_text())
        if not isinstance(item, dict):
            raise ValueError(f"Expected an object in {relative}")
        if len(relative.parts) == 2 and relative.parent.name in HOSTS:
            model = relative.parent.name
            if (
                not re.fullmatch(r"(engineering-\d{2}|knowledge-v?\d{2,3})\.json", path.name)
                or item["model"] != HOSTS[model][1]
                or item["id"] != path.stem
                or item.get("status") not in RESPONSE_STATES
                or not re.fullmatch(r"[0-9a-f]{64}", item.get("prompt_sha256", ""))
            ):
                raise ValueError(f"Invalid response {relative}")
            if dest.exists():
                previous = json.loads(dest.read_text())
                if previous == item:
                    continue
                if not is_retry(previous, item):
                    raise ValueError(f"Refusing to replace an existing attempt in {relative}")
        elif str(relative) in {f"{k}-code.json" for k in (*HOSTS, "reference")}:
            if item["configuration"]["run"] != run.name:
                raise ValueError(f"Wrong run in {relative}")
            inputs, results = item.get("inputs"), item.get("results")
            if (
                not isinstance(inputs, dict) or not isinstance(results, dict)
                or len(inputs) != CONTRACT_COUNT or inputs.keys() != results.keys()
                or any(
                    not re.fullmatch(r"[0-9]{2,3}", key)
                    or not re.fullmatch(r"[0-9a-f]{64}", str(inputs[key]))
                    or (result != {"id": key, "status": "no_answer"} and not valid_result(key, result))
                    for key, result in results.items()
                )
            ):
                raise ValueError(f"Incomplete or invalid executable results in {relative}")
            model = path.name[:-len("-code.json")]
            protect_blinded(run, model, item)
            if model != "reference":
                if item["model"] != HOSTS[model][1]:
                    raise ValueError(f"Wrong model in {relative}")
                for key, expected in inputs.items():
                    name = Path(model) / f"knowledge-{key}.json"
                    result = stage / name if (stage / name).exists() else run / name
                    if (
                        result.is_symlink() or result.parent.is_symlink()
                        or submission(json.loads(result.read_text())) != expected
                    ):
                        raise ValueError(f"Stale executable results for {name}")
        else:
            raise ValueError(f"Unexpected download {relative}")
        updates.append((path, dest))
    for path, dest in updates:
        dest.parent.mkdir(mode=0o700, exist_ok=True)
        path.replace(dest)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default=DEFAULT_RUN, type=run_name)
    run = ROOT / "runs" / parser.parse_args().name
    remote = os.environ.get("XIAOBOTS_BENCHMARK_SSH", "")
    source = os.environ.get("XIAOBOTS_BENCHMARK_REMOTE_DATA") or "robotics-benchmarks"
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]*", remote):
        parser.error("Set XIAOBOTS_BENCHMARK_SSH to a trusted SSH alias")
    if not re.fullmatch("[a-zA-Z0-9_/][a-zA-Z0-9_./-]*", source) or ".." in source:
        parser.error("Invalid remote directory")
    if any(p.is_symlink() for p in [run.parent, run, *(run / m for m in HOSTS)]):
        parser.error("Refusing a symlinked run or model directory")
    run.mkdir(mode=0o700, parents=True, exist_ok=True)
    includes = ["--include=/reference-code.json"]
    for m in HOSTS:
        includes.extend([
            f"--include=/{m}/", f"--include=/{m}-code.json",
            f"--include=/{m}/engineering-*.json", f"--include=/{m}/knowledge-*.json",
        ])
    with tempfile.TemporaryDirectory(dir=run, prefix=".fetch-") as stage:
        subprocess.run([
            "rsync", "-rt", "--chmod=D700,F600", "-e",
            "ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no",
            *includes, "--exclude=*", f"{remote}:{source}/runs/{run.name}/", stage + "/",
        ], check=True)
        try:
            install(Path(stage), run)
        except (KeyError, ValueError, OSError, TypeError) as exc:
            parser.error(f"Cannot import trial {run.name}. {exc}")


if __name__ == "__main__":
    main()
