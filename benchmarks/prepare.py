"""Build or verify the private prompt export from the trainer's pinned release."""

import argparse
import hashlib
import json
import os
import sys
from tempfile import NamedTemporaryFile

from bench import CALIBRATION, CONTRACT_COUNT, QUESTION_COUNT
from paths import REPO, ROOT, SFT

sys.path.insert(0, str(REPO / "ansible/roles/sft/files"))
import release


def build(splits, contracts):
    """Only the user text and optional interface description go to the candidate."""
    if len(splits["test"]) != QUESTION_COUNT or len(contracts) != CONTRACT_COUNT:
        raise ValueError("unexpected test or API contract count")
    prompts, index = {}, {}
    for split, lines in [("validation", CALIBRATION), ("test", range(1, QUESTION_COUNT + 1))]:
        for n in lines:
            row = splits[split][n - 1]
            key = ("v" if split == "validation" else "") + f"{n:02d}"
            prompt = row["messages"][0]["content"]
            if key in contracts:
                contract = contracts[key]
                if (
                    split != "test"
                    or row["task_type"] != "implementation"
                    or not isinstance(contract, str)
                    or not contract.strip()
                ):
                    raise ValueError("unexpected contract for " + key)
                prompt += "\n\n" + contract
            prompts[key] = prompt
            index[key] = {
                "split": split,
                "line": n,
                "group": row["split_group"],
                "category": row["task_type"],
            }
    if not contracts.keys() <= prompts.keys():
        raise ValueError("missing implementation question")
    return {"questions": prompts, "index": index}


def check_history():
    """Keep the original comparison cohort verifiable without a second dataset."""
    audit = json.loads((SFT / "audit/checks.json").read_text())
    if audit["dataset"] != release.DIGEST:
        raise ValueError("the dataset audit does not match this release")
    sums = json.loads((ROOT / "runs/release.json").read_text())
    for split, count in [("train", 350), ("validation", 55), ("test", 56)]:
        name = split + ".jsonl"
        prefix = b"".join((SFT / name).read_bytes().splitlines(keepends=True)[:count])
        if hashlib.sha256(prefix).hexdigest() != sums[name]:
            raise ValueError(f"historical {split} prefix changed")


def export(check=False):
    splits = release.load_verified(SFT)
    dest = ROOT / "knowledge"
    contracts = json.loads((dest / "contracts.json").read_text())
    files = build(splits, contracts)
    if check:
        check_history()
        rubrics = json.loads((dest / "rubric.json").read_text())
        ids = {k for k in files["questions"] if k.isdecimal()}
        if set(rubrics) != ids or any(
            len(set(r["criteria"])) != 5 or len(r["criteria"]) != 5 or r["required"] != [1, 2]
            for r in rubrics.values()
        ):
            raise ValueError("invalid or incomplete knowledge rubrics")
    for name, obj in files.items():
        path = dest / f"{name}.json"
        content = (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode()
        if check:
            if path.read_bytes() != content:
                raise ValueError(f"stale benchmark export in {path}")
        else:
            with NamedTemporaryFile(dir=dest, delete=False) as stream:
                stream.write(content)
            os.replace(stream.name, path)
    print(
        release.DIGEST, QUESTION_COUNT, "test questions,", len(CALIBRATION), "calibration prompts"
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify exports, rubrics and historical prefixes without writing",
    )
    args = parser.parse_args()
    try:
        export(args.check)
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(f"Cannot prepare private benchmark in {ROOT} from {SFT}. {exc}")
