#!/usr/bin/env bash
# The key comes from a private file or the caller's stdin, never an argument.
set -euo pipefail
umask 077
client="$(dirname "$0")/../bench.py"
if [[ -n ${XIAOBOTS_BENCHMARK_KEY_FILE:-} ]]; then
    [[ -f $XIAOBOTS_BENCHMARK_KEY_FILE && -r $XIAOBOTS_BENCHMARK_KEY_FILE ]] || exit 2
    exec python3 -B -u "$client" "$@" < "$XIAOBOTS_BENCHMARK_KEY_FILE"
fi
exec python3 -B -u "$client" "$@"
