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
Flash Linear Attention, AdamW, and activation checkpointing. It trains rank-16
LoRA adapters on the decoder and multi-token prediction projections. The
vision tower is omitted. The routed experts are frozen but expand to BF16 at
load time. The [published measurements](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/mistralai/NemoChonk-Flash-422B-A24B-Preview)
use GB300 GPUs. Memory fit and training speed on this two-node PCIe configuration
remain unverified until a GPU run completes.

The [validation recipe](../../../training/agent/sft/validation_recipe.py)
measures the untrained adapter before the first update. It repeats the same
validation pass after updates 10, 20, 30, 40, 50, 60 and 62. Rank zero records
zero-based steps starting with -1 in `output/checkpoints/validation.jsonl`.
The play requires all eight finite losses and 31,666 supervised tokens per pass.

Each node runs a bounded `mistral-sft.service` unit. A service cleanup hook
releases its own resources. On `blackwells1` the launcher first checks that
Hermes is idle, records which replicas are running and stops them together.
The cleanup hook restarts only those replicas, including on a failed run.
To cancel, stop that unit on **both** machines. Inspect each node's
`/srv/mistral/runs/<name>/train.log`. Rank zero on `blackwells1` writes
`output/checkpoints/epoch_*/model/adapter_model.safetensors` and the metrics.
Optimizer state is omitted. Each run starts from the pinned base.
The adapter remains separate for evaluation. Serving the candidate through
vLLM requires a verified conversion or compatible adapter loader.
