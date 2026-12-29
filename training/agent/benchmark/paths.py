"""Code and private evaluation assets live in separate directories."""

import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[2]  # <checkout>/training/agent/benchmark


def private_root(variable, sibling):
    root = Path(os.environ.get(variable) or REPO.parent / sibling).expanduser().resolve()
    if root.is_relative_to(REPO):
        raise ValueError(f"{variable} must point outside the checkout")
    return root


ROOT = private_root("XIAOBOTS_BENCHMARK_DATA", "robotics-benchmarks")
SFT = private_root("XIAOBOTS_SFT_DATA", "sft-data")
