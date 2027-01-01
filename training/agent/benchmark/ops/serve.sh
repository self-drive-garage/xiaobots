#!/usr/bin/env bash
# Explicit, manual launch of a loopback vLLM server. No service management.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
die() { echo "$*" >&2; exit 2; }
[[ $# == 1 ]] || die "Usage: bash ops/serve.sh flash|qwen"
[[ -n ${XIAOBOTS_BENCHMARK_HOST:-} && $(hostname -s) == "$XIAOBOTS_BENCHMARK_HOST" ]] ||
    die "Set XIAOBOTS_BENCHMARK_HOST to the approved machine's short hostname"
key=${XIAOBOTS_BENCHMARK_KEY_FILE:?Provide the private key file path}
image=${XIAOBOTS_VLLM_IMAGE:?Provide the local vLLM image digest}
gpus=${GPU_IDS:?Choose free GPU IDs explicitly}
[[ $key == /* && $key != *,* && -s $key && -f $key && -r $key ]] || die "Invalid key file"
[[ $image =~ ^vllm/vllm-openai@sha256:[a-f0-9]{64}$ ]] || die "Pin a vLLM image by digest"
[[ $gpus =~ ^[0-9]+(,[0-9]+)*$ ]] || die "Use comma-separated GPU IDs"
IFS=, read -r -a ids <<< "$gpus"
tp=${#ids[@]}
[[ $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) -eq $tp ]] || die "Repeated GPU"
case "$1:$tp" in
    flash:4|flash:8)
        parser=mistral
        args=(--tokenizer-mode mistral --config-format mistral)
        draft='{"method":"mtp","num_speculative_tokens":3}'
        ;;
    qwen:1|qwen:2)
        parser=qwen4
        args=(--trust-remote-code --enable-prefix-caching --disable-flashinfer-autotune
              --kv-cache-dtype "${QWEN_KV:-nvfp4}" --attention-config.indexer_kv_dtype fp8)
        draft='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
        ;;
    *) die "Use four or eight GPUs for Flash or one or two GPUs for Qwen" ;;
esac
case "${XIAOBOTS_BENCHMARK_VISION:-0}:$1" in
    0:*) args+=(--language-model-only) ;;
    1:flash) args+=(--limit-mm-per-prompt '{"image":2}') ;;
    *) die "Use XIAOBOTS_BENCHMARK_VISION=1 for Flash or leave it unset" ;;
esac
replica=${REPLICA:-0}
[[ $replica =~ ^[0-3]$ && ($1 == qwen || $replica == 0) ]] || die "Invalid replica"
read -r base model < <(python3 -B -c 'from bench import HOSTS; import sys; print(*HOSTS[sys.argv[1]])' "$1")
port=$((base + replica))
model_dir=$(python3 -B ops/stage.py "$1" --check-only)
[[ $model_dir == /* && $model_dir != *,* && -d $model_dir ]] || die "Invalid checkpoint path"
if ((tp > 1)); then args+=(--disable-custom-all-reduce); fi
if [[ ${MTP:-1} == 1 ]]; then args+=(--speculative-config "$draft"); fi
if [[ ${EAGER:-0} == 1 ]]; then args+=(--enforce-eager); fi
exec docker run --rm --pull=never --init --name "robotics-bench-$1-$replica" \
    --network=host --security-opt=no-new-privileges --user "$(id -u):$(id -g)" \
    --gpus "\"device=$gpus\"" --shm-size=64g --ulimit memlock=-1:-1 \
    -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    -e VLLM_HOST_IP=127.0.0.1 -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
    -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e VLLM_NO_USAGE_STATS=1 \
    -e DO_NOT_TRACK=1 -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
    --mount "type=bind,src=$model_dir,dst=/model,readonly" \
    --mount "type=bind,src=$key,dst=/run/secrets/key,readonly" \
    --entrypoint /bin/bash "$image" -ec '
        VLLM_API_KEY=$(</run/secrets/key)
        [[ -n $VLLM_API_KEY ]]
        export VLLM_API_KEY
        exec vllm serve /model "$@"
    ' serve --host 127.0.0.1 --port "$port" --served-model-name "$model" \
    --tensor-parallel-size "$tp" --max-model-len 65536 \
    --max-num-seqs "${MAX_SEQS:-32}" --gpu-memory-utilization "${GPU_UTIL:-0.92}" \
    --enable-auto-tool-choice --tool-call-parser "$parser" --reasoning-parser "$parser" \
    "${args[@]}"
