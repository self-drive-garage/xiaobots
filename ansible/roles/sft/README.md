# Mistral 5 Flash supervised fine-tuning

```sh
./run sft.yml
```

This checks the three split files in `../../sft-data` on the controller.
The [exporter](../../../training/agent/sft/release.py) pins their combined SHA-256.
Use `-e sft_data=/absolute/path` for the same release at another location.
The generator guide is `../../gen-sft-data.md` relative to the Ansible directory.

See the [SFT code and dataset format](../../../training/agent/sft/README.md)
for local checks and the [benchmark](../../../training/agent/benchmark/README.md)
for evaluation. The role stages the Python token checker beside `recipe.yaml`
in the training container. The dataset validator and exporter run on the
controller.

## Start a candidate

**This command pauses both Mistral replicas and uses all 16 GPUs.** Run only after
finishing active agent work and recording the base model's held-out results.

```sh
./run sft.yml -e sft_run=flash-001
```

Use a fresh name and the full inventory. Both machines must communicate over
the inventory interface on TCP 29487 and the ephemeral ports used by NCCL
and Gloo. Each host needs its own copy of the model and room for the training
image. The play verifies the base files, snapshots the run, builds the image,
and checks the actual training and validation batches before taking GPUs.
The container mounts only the exported messages, trainer, read-only checkpoint
and private output directory. The dataset folder, audits and test examples
are excluded.

The [recipe](files/recipe.yaml) adapts NVIDIA's [Flash LoRA example](https://github.com/NVIDIA-NeMo/Automodel/blob/5dafb6a4717bb914b144ed457d7b9a10bdefb1b8/examples/vlm_finetune/nemochonk/nemochonk_flash_medpix_packed_lora_gb300.yaml)
for text, FSDP2, 16-way expert parallelism, PyTorch attention and expert dispatch,
Flash Linear Attention, AdamW, and activation checkpointing. Hybrid sharding
keeps non-expert parameter gathers within each eight-GPU host. The two hosts
synchronize adapter gradients and share all 16 expert ranks. The training
container uses four NCCL socket threads with four sockets per thread to
parallelize transfers over the inter-host link. It trains rank-256
LoRA adapters on the decoder and multi-token prediction projections.
Alpha 512 preserves the previous alpha-to-rank ratio of 2. The
vision tower is omitted. The routed experts are frozen but expand to BF16 at
load time. The [published measurements](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/mistralai/NemoChonk-Flash-422B-A24B-Preview)
use GB300 GPUs. Memory fit and training speed on this two-node PCIe configuration
remain unverified until a GPU run completes.

The [validation recipe](../../../training/agent/sft/validation_recipe.py)
measures the untrained adapter before the first update. It repeats the same
validation pass every ten updates and at each epoch boundary. Five epochs
cover 310 updates with the original six-update learning-rate warmup. Rank zero records
zero-based steps starting with -1 in `output/checkpoints/validation.jsonl`.
The play requires all 36 finite validation losses and 31,666 supervised tokens per pass.

Each node runs a transient `mistral-sft.service` unit without a training time limit.
Ansible waits on both units in parallel using at least two forks (the default is five).
The launcher requires idle Hermes on `blackwells1`. Each host records and stops
its own active Flash replicas.
The cleanup hook restarts only those replicas, including on a failed run.
To cancel, stop that unit on **both** machines. Inspect each node's
`/srv/mistral/runs/<name>/train.log`. Rank zero on `blackwells1` writes
`output/checkpoints/epoch_*/model/adapter_model.safetensors` and the metrics.
At each validation after training starts, every rank writes its local adapter,
AdamW moments, schedulers, loaders and RNG state to its own host. Once all
ranks and the native PEFT export finish, rank zero publishes `retained.json`.
Both nodes keep the latest save and the save with the lowest validation loss.
The initial baseline is excluded from selection. A tie keeps the earlier save.

## Resume an interrupted run

Use the same name, checkout, hosts and GPU ordering. Keep both hosts' run
directories. The restart shards are distributed across both local disks.
The following command requires a completed save and checks the staged inputs,
training image, model, release and all sixteen rank files before launch.

```sh
./run sft.yml -e sft_run=flash-001 -e sft_resume=true
```

Resume starts at the next update after the latest committed save. Work since
that save is repeated. An interruption before the first checkpoint needs a new
run name. The original single-epoch adapter-only runs cannot resume. The full
run checks all 310 training records, 205,451 supervised tokens in each epoch,
and the validation history before reloading both retained adapters on CPU.

## Compare with the original

After a successful run, use the same checkout and run name. The play exports
the retained adapter with the lowest validation loss. The comparison
deploy uses the pinned runtime, a working base on each host, and the original
training image on blackwells1. It requires an additional 241 GiB for a separate
private native model there. Schedule deployment when the replicas are idle.

```sh
./run comparison.yml -e sft_run=flash-001
python3 -B ../training/agent/benchmark/compare.py 'How would you test an odometry timestamp offset?'
```

The [converter](files/merge_flash.py) checks the base receipt, maps all 289 LoRA
pairs to 489 native weights and folds each scaled update into the original
projection in FP32, rounding once to BF16. It reverses the training layout for
fused projections, preserves packed experts and refuses to replace a completed
export. The original model and adapter stay read-only. Conversion and serving
use different precision paths from training, so compare generated answers.

Each host runs the same two four-GPU replicas behind its private router.
Blackwells0 serves the original ID. Blackwells1 serves
`xiaobots/flash-sft-<run>` and accepts the original ID for existing Hermes
sessions. Both aliases on that host use the candidate. The comparison command
checks both catalogs and runs one identical request on each host, bypassing
agent history and retrieval. It also accepts a prompt on stdin. Keys stay on
the servers. Running `./run inference.yml` restores the base on blackwells1.
