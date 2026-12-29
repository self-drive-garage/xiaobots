"""Prepare identity-free grade packets and aggregate first-attempt scores."""

import argparse
import csv
import json
import os
import secrets
from collections import Counter, defaultdict
from datetime import datetime
from statistics import mean, median

from bench import (
    CONTRACT_COUNT,
    DEFAULT_RUN,
    ENGINEERING_COUNT,
    HOSTS,
    knowledge_ids,
    run_name,
    sha,
)
from paths import ROOT
from review import digest, load_case

MODELS = list(HOSTS)
MINUTES = [2, 5, 15, 60, 120]
ORIGINAL_COUNT = 56


def read(p):
    return json.loads(p.read_text())


def write(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def run_directory(name):
    folder = ROOT / "runs" / run_name(name)
    if not folder.is_dir() or folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError(f"No local run directory for {name}")
    return folder


def records(run, ids):
    questions = read(ROOT / "knowledge/questions.json")
    info = read(ROOT / "knowledge/index.json")
    rubrics = read(ROOT / "knowledge/rubric.json")
    contracts = read(ROOT / "knowledge/contracts.json")
    if (
        set(ids) != {k for k, v in info.items() if v["split"] == "test"}
        or set(ids) != set(rubrics)
        or len(contracts) != CONTRACT_COUNT
        or not set(contracts) <= set(ids)
    ):
        raise ValueError("Knowledge questions, index, rubrics and contracts do not agree")
    engineering = [f"{num:02}" for num in range(1, ENGINEERING_COUNT + 1)]
    for suite, cases in [("knowledge", ids), ("engineering", engineering)]:
        for key in cases:
            task = suite + "-" + key
            if suite == "knowledge":
                question = questions[key]
                group = info[key]["group"]
                cat = info[key]["category"]
                rubric = rubrics[key]
            else:
                question, files = load_case(ROOT / "engineering" / key / "input")
                rubric = read(ROOT / "engineering" / key / "rubric.json")
                group = rubric["group"]
                cat = rubric["kind"]
            for model in MODELS:
                folder = run / model
                result = folder / (task + ".json")
                if not result.exists():
                    continue
                record = read(result)
                if (
                    record["id"] != task
                    or record["prompt_sha256"] != sha(question)
                    or record["model"] != HOSTS[model][1]
                ):
                    raise ValueError(f"Unexpected task, prompt or model in {result}")
                if suite == "engineering" and record["files_sha256"] != digest(
                    json.dumps(dict(files), sort_keys=True)
                ):
                    raise ValueError(f"Engineering fixture changed for {task}")
                check = None
                if suite == "knowledge" and key in contracts:
                    code = run / (model + "-code.json")
                    if not code.exists():
                        continue
                    check = read(code)[key]
                    if not isinstance(check, dict) or check.get("status") not in {
                        "pass",
                        "fail",
                        "review",
                        "no_answer",
                    }:
                        raise ValueError(f"Invalid executable result for {model} {task}")
                yield model, task, question, group, cat, rubric, check, record


def packets(run):
    review = run / "review"
    key_file = run / "key.json"
    review.mkdir(exist_ok=True)
    keys = read(key_file) if key_file.exists() else {}
    packets = defaultdict(dict)
    for model, task, question, group, category, rubric, check, row in records(run, knowledge_ids()):
        id_ = model + "/" + task
        if row["status"] != "complete":
            continue
        answer = row["answer"]
        if id_ not in keys:
            keys[id_] = [secrets.token_hex(5), sha(answer)]
        label, checksum = keys[id_]
        if sha(answer) != checksum:
            raise ValueError("answer changed after blinding")
        if not packets[task]:
            packets[task] = {"question": question, "criteria": rubric["criteria"], "answers": {}}
        packets[task]["answers"][label] = {"text": answer, "checks": check}
    write(key_file, keys)
    for task, data in packets.items():
        data["answers"] = dict(sorted(data["answers"].items()))
        write(review / (task + ".json"), data)
    print(
        "Blinded",
        len(keys),
        "answers in",
        len(packets),
        "packets. Keep key.json outside the review.",
    )


def scores(run, interim=False):
    ids = knowledge_ids()
    keys = read(run / "key.json")
    grades = {}
    for path in (run / "review").glob("grades-*.json"):
        values = read(path)
        if set(values) & set(grades):
            raise ValueError("duplicate review " + str(path))
        grades.update(values)
    data = []
    attempts = list(records(run, ids))
    expected = len(ids) + ENGINEERING_COUNT
    totals = Counter(item[0] for item in attempts)
    cohort = [m for m in MODELS if totals[m] == expected]
    if not cohort or (not interim and len(cohort) != len(MODELS)):
        raise ValueError(
            f"Need {len(ids)} knowledge and {ENGINEERING_COUNT} engineering cases per model, including code checks"
        )
    for m, task, q, g, c, r, check, row in attempts:
        if m not in cohort:
            continue
        suite, num = task.split("-")
        complete = row["status"] == "complete"
        bits = note = label = ""
        if complete:
            label, checksum = keys[m + "/" + task]
            if sha(row["answer"]) != checksum:
                raise ValueError("answer changed after blinding")
            if label not in grades:
                raise ValueError("missing grade " + task + " " + label)
            bits, note = grades[label]
            if len(bits) != 5 or not set(bits) <= set("01"):
                raise ValueError("invalid grade " + task + " " + label)
        score = bits.count("1") if complete else None
        accepted = bool(
            complete
            and score >= 4
            and all(bits[n - 1] == "1" for n in r["required"])
            and (check is None or check["status"] == "pass")
        )
        data.append(
            {
                "model": m,
                "benchmark": suite,
                "case": num,
                "group": g,
                "category": c,
                "review_id": label,
                "state": row["status"],
                "criteria": bits,
                "score": score,
                "passed": int(accepted),
                "code": check["status"] if check else "",
                "words": row["words"],
                "elapsed_s": row["elapsed_s"],
                "generated": row["generated"],
                "stream_tps": row["stream_tps"],
                "end_to_end_tps": row["end_to_end_tps"],
                "tools": row.get("operations", 0),
                "concurrency": row["concurrency"],
                "note": note,
            }
        )
    if any(r["state"] == "error" for r in data):
        raise ValueError("unresolved infrastructure errors")
    summary = {}
    for m in cohort:
        ds = [r for r in data if r["model"] == m]
        k = [r for r in ds if r["benchmark"] == "knowledge"]
        e = [r for r in ds if r["benchmark"] == "engineering"]
        x = e[1:9]
        original = [r for r in k if int(r["case"]) <= ORIGINAL_COUNT]
        if len(original) != ORIGINAL_COUNT or len({r["group"] for r in original}) != 52:
            raise ValueError("The historical knowledge subset changed")
        out = knowledge_summary(k)
        out.update(
            original=knowledge_summary(original),
            transfer=sum(r["passed"] for r in x),
            gear=e[0]["score"],
            gear_hit=e[0]["criteria"].startswith("11"),
            control=e[-1]["score"],
            control_identified=e[-1]["criteria"].startswith("1"),
            compliant=sum(r["words"] <= 150 and r["state"] == "complete" for r in e),
            statuses=dict(Counter(r["state"] for r in ds)),
        )
        for title, rows in [("questions", k), ("reviews", e), ("transfer_only", x)]:
            valid = [r for r in rows if r["state"] == "complete"]
            tps = [r["stream_tps"] for r in valid if r["stream_tps"]]
            passing = [r for r in rows if r["passed"]]
            raw = [read(run / m / (r["benchmark"] + "-" + r["case"] + ".json")) for r in rows]
            times = [datetime.fromisoformat(r["started"]).timestamp() for r in raw]
            wall = max(a + b["elapsed_s"] for a, b in zip(times, raw)) - min(times)
            out[title] = {
                "median_s": round(median(r["elapsed_s"] for r in valid), 1) if valid else None,
                "median_passing_s": round(median(r["elapsed_s"] for r in passing), 1)
                if passing
                else None,
                "median_stream_tps": round(median(tps), 2) if tps else None,
                "wall_s": round(wall, 1),
                "generated": sum(r["generated"] for r in rows),
                "passed_by_minute": {
                    n: sum(r["elapsed_s"] <= 60 * n for r in passing) for n in MINUTES
                },
            }
        summary[m] = out
    with (run / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    write(run / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def knowledge_summary(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r["passed"])
    return {
        "knowledge": sum(r["passed"] for r in rows),
        "questions_total": len(rows),
        "group_percent": round(mean(map(mean, by.values())) * 100, 1),
        "groups_total": len(by),
        "code": sum(r["code"] == "pass" for r in rows),
        "code_total": sum(bool(r["code"]) for r in rows),
    }


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["blind", "summarize", "interim"])
    parser.add_argument("--run", default=DEFAULT_RUN)
    args = parser.parse_args()
    try:
        run = run_directory(args.run)
    except ValueError as exc:
        parser.error(str(exc))
    if args.action == "blind":
        packets(run)
    else:
        scores(run, interim=args.action == "interim")
