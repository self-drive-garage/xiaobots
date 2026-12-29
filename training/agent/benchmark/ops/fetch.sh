#!/usr/bin/env bash
# Retrieve model responses and code-check summaries only. Never mirror a dataset.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
remote=${XIAOBOTS_BENCHMARK_SSH:?Set the approved SSH alias}
source_dir=${XIAOBOTS_BENCHMARK_REMOTE_DATA:-robotics-benchmarks}
[[ $remote =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || exit 2
[[ $source_dir =~ ^[A-Za-z0-9_/][A-Za-z0-9_./-]*$ && $source_dir != *..* ]] || exit 2
destination=$(python3 -B - "$@" <<'PY'
import argparse
from bench import DEFAULT_RUN, HOSTS, ROOT, run_name
parser = argparse.ArgumentParser(usage="bash ops/fetch.sh [NAME]", add_help=False)
parser.add_argument("name", nargs="?", default=DEFAULT_RUN, type=run_name)
run = ROOT / "runs" / parser.parse_args().name
if any(p.is_symlink() for p in [run.parent, run, *(run / m for m in HOSTS)]):
    parser.error("refusing a symlinked run or model directory")
run.mkdir(mode=0o700, parents=True, exist_ok=True)
print(run)
PY
)
models=()
while IFS= read -r model; do
    models+=("--include=/$model/" "--include=/$model-code.json"
             "--include=/$model/engineering-*.json" "--include=/$model/knowledge-*.json")
done < <(python3 -B -c 'from bench import HOSTS; print(*HOSTS, sep="\n")')
rsync -rt --chmod=D700,F600 -e 'ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no' \
    "${models[@]}" --include=/reference-code.json --exclude='*' \
    "$remote:$source_dir/runs/${destination##*/}/" "$destination/"
