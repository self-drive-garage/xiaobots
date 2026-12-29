"""Pipe only contract-task reference answers to the private evaluator."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import CONTRACT_COUNT
from paths import ROOT, SFT
from prepare import build, release


def references():
    contracts = json.loads((ROOT / "knowledge/contracts.json").read_text())
    splits = release.load_verified(SFT)
    for name, expected in build(splits, contracts).items():
        if json.loads((ROOT / "knowledge" / f"{name}.json").read_text()) != expected:
            raise ValueError(f"Stale benchmark export for {name}")
    answers = {
        f"{number:02}": row["messages"][1]["content"]
        for number, row in enumerate(splits["test"], 1)
        if f"{number:02}" in contracts and row["task_type"] == "implementation"
    }
    if len(answers) != CONTRACT_COUNT or answers.keys() != contracts.keys():
        raise ValueError("API contracts do not match the pinned test split")
    return {"dataset": release.DIGEST, "answers": answers}


if __name__ == "__main__":
    if sys.stdout.isatty():
        sys.exit("Pipe the private answers directly into the isolated grader")
    json.dump(references(), sys.stdout)
