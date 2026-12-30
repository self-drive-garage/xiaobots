#!/bin/bash
# Both hosts run the same command in separate transient systemd units.
set -euo pipefail
umask 077
lock=/run/mistral-training.lock
units=(mistral-inference@0.service mistral-inference@1.service)
active=()
if [[ $1 == release ]]; then
    # ExecStopPost runs after failure, cancellation and success.
    [[ -n ${INVOCATION_ID:-} && -f $lock/owner && $(<"$lock/owner") == "$INVOCATION_ID" ]] || exit 0
    if [[ -s $lock/container ]]; then
        cid=$(<"$lock/container")
        if docker inspect "$cid" &>/dev/null; then
            # The --rm container may disappear between inspect and stop.
            if ! docker stop -t 45 "$cid" >/dev/null && docker inspect "$cid" &>/dev/null; then
                echo "Could not stop the training container" >&2
                exit 1
            fi
        fi
    fi
    if [[ -e $lock/container ]]; then unlink "$lock/container"; fi
    for unit in "${units[@]}"; do
        if [[ -f $lock/$unit ]]; then
            active+=("$unit")
            unlink "$lock/$unit"
        fi
    done
    unlink "$lock/owner"
    rmdir "$lock"
    if (( ${#active[@]} )); then systemctl start --no-block "${active[@]}"; fi
    exit 0
fi

action=$1
run=$2
image=$3
model=$4
worker=$(id -u mistral):$(id -g mistral)
# NeMo calls getpass.getuser() even when the host UID has no container passwd entry.
args=(--rm --pull=never --init --user "$worker" --security-opt=no-new-privileges
      -e LOGNAME=mistral -e USER=mistral
      -e HOME=/tmp -e PYTHONPATH=/sft:/opt/Automodel -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1
      -e HF_HUB_DISABLE_TELEMETRY=1 -e PYTHONDONTWRITEBYTECODE=1 -e WANDB_MODE=disabled
      -v "$model:/model:ro" -v "$run/data:/data:ro" -v "$run/files:/sft:ro"
      --workdir /tmp --entrypoint /opt/venv/bin/python)
if [[ $action == verify ]]; then
    exec docker run "${args[@]}" --network=none -e OMP_NUM_THREADS=4 \
        -v "$run/output:/output:ro" "$image" /sft/check_tokens.py --verify-run /output/checkpoints 31666
fi
if [[ $action == check ]]; then
    exec docker run "${args[@]}" --network=none "$image" /sft/check_tokens.py
fi
[[ $action == train && $# == 8 && -n ${INVOCATION_ID:-} ]]
[[ $8 == fresh || $8 == resume ]]
rank=$5
master=$6
port=$7
exec >>"$run/train.log" 2>&1
mkdir -m 0700 "$lock"
echo "$INVOCATION_ID" > "$lock/owner"
for unit in "${units[@]}"; do
    if systemctl is-active --quiet "$unit"; then active+=("$unit"); fi
done
if [[ $rank == 0 ]]; then
    state=/srv/hermes/state/gateway_state.json
    if [[ -e $state ]] || systemctl is-active --quiet hermes-remote.service; then
        python3 - "$state" <<'PY'
import http.client
import json
import sys
from pathlib import Path

try:
    path = Path(sys.argv[1])
    state = json.loads(path.read_text(encoding="utf-8"))
    count, work = state["active_agents"], state.get("active_work")
    # A previous idle snapshot alone cannot show that the live gateway is idle.
    token = path.with_name("session-token").read_text(encoding="utf-8").strip()
    gateway = http.client.HTTPConnection("127.0.0.1", 9120, timeout=10)
    gateway.request("GET", "/api/hermes/update/active-work", headers={"Authorization": "Bearer " + token})
    response = gateway.getresponse()
    if response.status != 200:
        raise ValueError("Gateway check failed")
    pending = json.load(response)["count"]
except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
    sys.exit("Cannot confirm Hermes is idle. Inference remains online.")
if type(count) is not int or count != 0 or work not in (None, []) or type(pending) is not int or pending != 0:
    sys.exit("Hermes has active work or an invalid status. Inference remains online.")
PY
    fi
fi
if (( ${#active[@]} )); then
    # Record both replicas before stopping, including a previously deployed baseline.
    for unit in "${active[@]}"; do touch "$lock/$unit"; done
    systemctl stop "${active[@]}"
fi
for _ in {1..60}; do
    users=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -n $users ]] || break
    sleep 2
done
[[ -z $users ]] || { echo "Another workload occupies the GPUs"; exit 1; }
exec docker run "${args[@]}" --name mistral-sft --cidfile "$lock/container" \
    --network=host --device nvidia.com/gpu=all --shm-size=64g --ulimit memlock=-1:-1 \
    --env-file /etc/mistral/nccl.env -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e NCCL_SOCKET_NTHREADS=4 -e NCCL_NSOCKS_PERTHREAD=4 -e FLASH_START="$8" \
    -v "$run/output:/output" "$image" -m torch.distributed.run \
    --nnodes=2 --nproc-per-node=8 --node-rank="$rank" --master-addr="$master" \
    --master-port="$port" --rdzv-conf=timeout=600 --max-restarts=0 \
    -m nemo_automodel.cli.app /sft/recipe.yaml
