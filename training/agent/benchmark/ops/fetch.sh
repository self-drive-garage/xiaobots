#!/usr/bin/env bash
# Keep the public command stable while staging and validating downloads in Python.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -B ops/fetch.py "$@"
