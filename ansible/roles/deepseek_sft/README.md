# Distributed DeepSeek SFT

Deployment installs the trainer. It does not start a training job. The separate
SFT play pauses inference and runs the cluster NCCL preflight before training.
Run from the Ansible directory with at least two Ansible forks.

```sh
./run sft.yml -e deepseek_sft_dataset="$PWD/roles/deepseek_sft/tests/smoke.jsonl" \
  -e deepseek_sft_run_id=smoke-001
```

Provide an absolute path to a JSONL file on the Mac with at least two rows.
Each row accepts an optional system message followed by one or more user and
assistant pairs. Only text is supported. The final assistant response and its
end-of-sentence token contribute to the loss. Earlier messages provide context.

```json
{"messages":[{"role":"user","content":"What is six times seven?"},{"role":"assistant","content":"42"}]}
```

## What trains

The adapter targets only the BF16 output projection. The quantized transformer,
Engram tables and vision tower stay frozen. This is a limited adaptation method
for text output. Training a full backbone or adapters throughout the transformer
would require a different memory budget and training runtime.

1. Each node uses eight GPUs and the base model to precompute hidden states for
   alternating rows. The [upstream encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/encoding/encoding.py)
   determines the target boundary. The pinned [SGLang model](https://github.com/sgl-project/sglang/blob/6b374a55/python/sglang/srt/models/deepseek_v4.py)
   normally exposes four residual streams. The training-only extension requests
   the actual normalized input to the head. A greedy prediction check detects a
   mismatch before optimization.
2. One 16-rank torchrun job partitions each node's target positions across its
   eight GPUs. Each step aggregates the gradients of two low-rank matrices and
   the global target-token count over all 16 ranks. A final odd row contributes
   once. The optimizer is AdamW. The output update is `B @ A` with scale 1.
3. The inference node saves `adapter.safetensors` and a reloaded, verified merged
   head. All other files in `merged/` are symlinks to the pinned base. Keep the
   base mounted at its absolute path. The trainer does not replace the base.

Defaults are rank 16, one epoch, learning rate 0.0002 and a 4096-token limit.
Override `deepseek_sft_rank`, `deepseek_sft_epochs`, `deepseek_sft_learning_rate`
or `deepseek_sft_max_tokens` before choosing a new run ID. Oversized examples
are rejected. Allow roughly 10 KiB of temporary storage per local answer token
and 4 GiB of spare disk space on each node.

## Verification and reuse

Both nodes write `/srv/deepseek/training/<run>/metrics.json` and a success
receipt. Reusing the same ID and identical inputs skips completed training.
Changed inputs or interrupted runs require a fresh ID. Scratch examples and
features are removed when the play exits normally or handles a task failure.
The smoke fixture exercises all 16 ranks with 58 target tokens. It provides no
evidence of improved answer quality.

After evaluating the result on held-out examples, set
`deepseek_serving_model_dir=/srv/deepseek/training/<run>/merged` when deploying
inference. Omitting this setting selects the original base model.

Run the CPU tests with PyTorch and safetensors available.

```sh
python3 -B -m unittest discover -s roles/deepseek_sft/tests -v
```
