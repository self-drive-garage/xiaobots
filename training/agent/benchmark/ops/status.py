"""Count expected records for one private run without opening model services."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import DEFAULT_RUN, FINAL_STATES, HOSTS, ROOT, run_name, work_items


def progress(folder, suite):
    if any(path.is_symlink() for path in (folder, folder.parent, folder.parent.parent)):
        raise ValueError(f"Unsafe run folder {folder}")
    counts = Counter()
    tasks = work_items(suite)
    for kind, key in tasks:
        path = folder / f"{kind}-{key}.json"
        if path.is_symlink():
            raise ValueError(f"Unsafe response path {path}")
        if path.is_file():
            row = json.loads(path.read_text())
            if row["id"] != path.stem:
                raise ValueError(f"Mismatched task ID in {path.name}")
            counts[row["status"]] += 1
    return len(tasks), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=run_name, default=DEFAULT_RUN)
    parser.add_argument("--model", choices=HOSTS)
    parser.add_argument("--suite", choices=["knowledge", "engineering", "pilot"])
    parser.add_argument("--ready", action="store_true", help="fail for missing or unresolved records")
    args = parser.parse_args()
    ready = True
    for model in [args.model] if args.model else HOSTS:
        folder = ROOT / "runs" / args.run / model
        for suite in [args.suite] if args.suite else ["knowledge", "engineering", "pilot"]:
            total, counts = progress(folder, suite)
            finished = sum(counts[status] for status in FINAL_STATES)
            print(model, suite, f"{finished}/{total}", dict(counts))
            ready &= finished == total
    return int(args.ready and not ready)


if __name__ == "__main__":
    sys.exit(main())
