"""Isolate new blinded submissions from prior review comments."""

import argparse
import os

from grade import DEFAULT_RUN, read, run_directory, write

os.umask(0o077)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", default=DEFAULT_RUN)
args = parser.parse_args()
REVIEW = run_directory(args.run) / "review"
graded = set()
for f in REVIEW.glob("grades-*.json"):
    graded.update(read(f))
remaining = {}
for prefix in ["knowledge", "engineering"]:
    for f in sorted(REVIEW.glob(prefix + "-[0-9]*.json")):
        data = read(f)
        ids = sorted(set(data["answers"]) - graded)
        if ids:
            remaining[f.stem] = ids
print(len(remaining), "cases to grade")
write(REVIEW / "pending.json", remaining)
