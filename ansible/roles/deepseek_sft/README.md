# Native DeepSeek V4.1 SFT

Deployment installs the trainer but does not start a job. The separate SFT play
validates the JSONL data, pauses inference on `blackwells1`, runs the native
training container, publishes a candidate, and restarts the previous endpoint.
Run from this Ansible directory. A two-node job needs at least two Ansible forks.

```sh
# Native-weight LoRA on one node (recommended for robotics corrections).
./run sft.yml --limit blackwells1 \
  -e deepseek_sft_dataset="$PWD/roles/deepseek_sft/tests/smoke.jsonl" \
  -e deepseek_sft_run_id=robotics-lora-001 -e deepseek_sft_mode=lora

# LoRA or full dense training on both nodes. Each node runs one process that
# uses all eight GPUs; only trainable gradients cross the slow inter-node link.
./run sft.yml -e deepseek_sft_dataset="$PWD/corrections.jsonl" \
  -e deepseek_sft_run_id=robotics-dense-001 -e deepseek_sft_mode=dense

# All routed experts trainable: one node, native FP4 on GPU, FP32 master in
# host tmpfs, and BF16 Adam moments/gradients/router replay on local NVMe.
./run sft.yml --limit blackwells1 -e deepseek_sft_mode=streamed \
  -e deepseek_sft_dataset="$PWD/corrections.jsonl" \
  -e deepseek_sft_run_id=robotics-streamed-001
```

`deepseek_sft_mode` is `lora` by default. `dense` and `lora` accept either one
`blackwells1` target or both sorted hosts. `streamed` deliberately requires one
`blackwells1` target: its full FP32 master is node-local, not a 34ms-RTT
cluster-shared tensor. Reuse of a run ID with identical inputs skips a complete
run; changed inputs or a partial run require a fresh ID.

## Data

Provide an absolute controller path to at least two JSONL rows. Each row has an
optional system message followed by user/assistant pairs and ends in the final
assistant correction. Only text is supported:

```json
{"messages":[{"role":"user","content":"What is six times seven?"},{"role":"assistant","content":"42"}]}
```

The native tokenizer applies the checkpoint chat template. Prompt tokens are
masked and only the final answer plus EOS contributes to cross entropy. Examples
over `deepseek_sft_max_tokens` (4096 by default) are rejected rather than
silently truncating the correction. Rows alternate between nodes in a two-node
job. Each local loss is divided by the global answer-token count and trainable
gradients use SUM allreduce, so an odd final row is weighted exactly once.

## What trains

| Mode | Trainable | Frozen/native | Save |
| --- | --- | --- | --- |
| `lora` | rank `deepseek_sft_rank` (16 default), alpha = 2*rank, on attention `q_a_proj/kv_proj/q_b_proj/o_a_proj/o_b_proj` and shared gate/up/down | All routed experts, Engram, vision/DSpark and every unadapted base weight | Real backward through the frozen native model; only adapted projections become BF16 in the merged checkpoint |
| `dense` | Every dense/shared projection, router, compressor/indexer, embedding and head | Routed packed FP4 experts and Engram | Only dense FP8 is individually materialized as trainable BF16; routed FP4 remains packed |
| `streamed` | All 384 routed experts per each of 40 layers, plus dense weights | Engram and non-text towers | One custom autograd bucket at a time; updated FP4 is copied back into the native fused tensors |

LoRA is `W_new = W_frozen + (alpha/rank) B A`, with random A and zero B, so the
initial model is exact. `wo_a` uses DeepSeek's grouped `[groups,out,in]` form.
This is not the retired cached-hidden/output-head trainer: gradients pass
through the actual native transformer.

The loader uses the pinned SGLang image's Torch/Transformers directly and the
unmodified DeepSeek V4.1 PR implementation vendored in `files/deepseek_v41`
(commit `62d7ebd`; see that directory's `README.md` for hashes and provenance).
Public Transformers releases do not yet register `deepseek_v41`, so the loader
registers the package dynamically and instantiates `DeepseekV41Config` and
`DeepseekV41ForCausalLM` directly. It uses `device_map="auto"` and retains the
checkpoint's native quantization by default; there is no runtime pip install and
no `bitsandbytes load_in_4bit`.
The actual checkpoint has `F8_E4M3` dense data, `I8` signed E2M1 pairs and
`F8_E8M0` scales. UE8M0 is decoded as `2^(byte-127)`. Fused expert scales use
`[:2304]` for `w1` and `[2304:]` for `w3`; `w2` has 72 groups.

## Streamed full-expert contract

For every active expert and layer, the custom MoE path:

1. Computes the router top-k indices/weights and saves them atomically to
   `/work/streamed/nvme/routes/<row>-layer<nn>.npz`. It processes only experts hit
   by this example and uses the same in-memory indices in the custom backward, so
   forward/backward cannot select different buckets. The router itself is frozen.
2. Decodes one `w1/w3/w2` bucket to BF16 for clamped SwiGLU. Routing weight is
   applied before `w2`, matching DeepSeek. No expert weight graph is retained in
   forward.
3. In backward, enables grad only for that bucket, recomputes it, returns the
   hidden-state gradient, and atomically submits its three FP32 gradient files to
   NVMe. Thus only one active expert bucket is recomputed at a time.
4. After the global backward, updates one host FP32 master with two BF16 Adam
   moments, packs E2M1/UE8M0, copies the packed values/scales into the owning
   layer, flushes and closes that bucket before opening the next. The step
   manifest is atomically renamed only after all active buckets complete.

The master directory is `/run/deepseek-master`, mounted as tmpfs with the
unprivileged `deepseek` UID/GID and bind-mounted into the container. Moments,
temporary gradients and router records are under `/work/streamed/nvme`, which is
the node's `/srv` NVMe. There is no BF16 expert checkpoint. At the actual
552B-parameter scale, FP32 masters are about 2.18TB and two BF16 moments are
another 2.18TB; the roughly 197GB Engram remains native in host memory. The
host has about 2.2TiB and NVMe about 2.8TB, so this fits only with the native
checkpoint and one active bucket, not with conventional all-GPU Adam.

After the last step, moments are deleted before saving: original native weights
plus the native candidate need about 1TB, whereas retaining moments and writing
a candidate would need about 3.2TB. The tmpfs, gradients, router records and
moments are removed on every exit. A completed
candidate is self-contained; optimizer resume is intentionally not claimed.

## Publication and verification

`blackwells1` writes:

- `adapter.safetensors` and `adapter_config.json` (LoRA A/B, or trainable dense
  state for dense/streamed);
- `metrics.json` with global answer-token counts and summed loss;
- `merged/`, a reloadable mixed-native HF checkpoint. Unmodified FP8/FP4 tensors
  stay quantized; only LoRA/dense trainable projections are BF16.

The success receipt records the dataset hash, exact model revision/image, mode,
rank, learning rates and token limit. The completion check requires the
adapter/config, metrics and merged index, not the retired fixed head shard.

After evaluation on identical unseen robotics tasks and critical regressions,
promote explicitly:

```sh
./run inference.yml --limit blackwells1 \
  -e deepseek_serving_model_dir=/srv/deepseek/training/<run>/merged
```

Omit that override to restore the original base. Training never promotes a
candidate merely because loss decreased. The smoke fixture exercises the data
path, not answer quality or SM120 kernel support; a real native GPU run is still
required before relying on a new training mode.

Run CPU tests with PyTorch and safetensors available:

```sh
python3 -B -m unittest discover -s roles/deepseek_sft/tests -v
./run sft.yml --syntax-check
```
