#!/bin/bash
# systemd runs release after a stop, timeout, or failed startup, even without SSH.
set -euo pipefail
lock=${KIMI_LOCK:-/etc/deepseek/training.lock}
endpoint=deepseek-inference.service

case "$1" in
check)
    [[ ! -e $lock ]] || { echo "GPU lock held at $lock" >&2; exit 1; }
    # Check the requested pinned memory, plus room for the runtime.
    available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    (( available >= (8 * $2 + 64) * 1024 * 1024 )) || {
        echo "Insufficient available host RAM for Kimi" >&2
        exit 1
    }
    # Allow only processes belonging to the managed inference container.
    users=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -n $users ]]; then
        systemctl is-active --quiet "$endpoint"
        owners=$(docker top deepseek-inference -eo pid)
        for pid in $users; do
            grep -Eq "^[[:space:]]*$pid[[:space:]]*$" <<<"$owners" || {
                echo "GPU in use by unrelated PID $pid" >&2
                exit 1
            }
        done
    fi
    ;;
start)
    mkdir -m 0700 "$lock"
    systemctl is-active "$endpoint" > "$lock/kimi" || [[ $? == 3 || $? == 4 ]]
    case $(<"$lock/kimi") in
        active|activating|reloading) systemctl stop "$endpoint" ;;
        inactive|failed|unknown) ;;
        *) echo "Endpoint is transitioning" >&2; exit 1 ;;
    esac
    # Recheck after acquiring the same lock used by SFT. Never kill other jobs.
    for _ in {1..30}; do
        users=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
        [[ -n $users ]] || exec "$2" "$lock/kimi.cid"
        sleep 4
    done
    echo "GPUs still in use by $users" >&2
    exit 1
    ;;
release)
    # An SFT run owns the directory if our mkdir failed.
    [[ -f $lock/kimi ]] || exit 0
    if [[ -s $lock/kimi.cid ]]; then
        docker rm --force "$(<"$lock/kimi.cid")" >/dev/null 2>&1 || true
    fi
    state=$(<"$lock/kimi")
    rm -f "$lock/kimi.cid" "$lock/kimi"
    rmdir "$lock"
    case $state in
        active|activating|reloading)
            systemctl reset-failed "$endpoint" || true
            systemctl start --no-block "$endpoint"
            ;;
    esac
    ;;
*) exit 2 ;;
esac
