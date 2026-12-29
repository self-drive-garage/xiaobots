#!/bin/bash
# Borrow the GPUs from the DeepSeek endpoint for one command, and give them back.
#
#     gpus.sh borrow LOG COMMAND...
#     gpus.sh give-back
#
# systemd runs both parts on the node itself. So the endpoint returns even if the command fails, somebody
# stops it, or the computer that started it loses its connection.
set -euo pipefail

endpoint=deepseek-inference.service
lock=${SFT_LOCK:-/etc/deepseek/training.lock}  # The endpoint does not start while this folder exists.
before=${SFT_BEFORE:-/run/sft.endpoint}        # What the endpoint did before. Only the owner of the lock writes it.

case $1 in
borrow)
    exec >>"$2" 2>&1
    mkdir -m 0700 "$lock" || { echo "Another training run holds $lock. If none is running, remove that folder with rmdir."; exit 1; }
    systemctl is-active "$endpoint" >"$before" || true
    case $(<"$before") in
        active | activating | reloading | deactivating) systemctl stop "$endpoint" ;;
    esac
    for _ in {1..30}; do
        users=$(nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader)
        [[ -n $users ]] || exec "${@:3}"
        sleep "${SFT_PAUSE:-4}"
    done
    echo "Other programs use the GPUs, so nothing was trained:"
    echo "$users"
    exit 1
    ;;
give-back)
    [[ -e $before ]] || exit 0
    docker rm --force sft >/dev/null 2>&1 || true
    state=$(<"$before")
    rmdir "$lock"
    rm "$before"
    case $state in
        active | activating | reloading)
            systemctl reset-failed "$endpoint" || true
            systemctl start --no-block "$endpoint"
            ;;
    esac
    ;;
esac
