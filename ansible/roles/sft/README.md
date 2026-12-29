# Mistral 5 Flash supervised fine-tuning

```sh
./run sft.yml
```

This checks the three split files in `../../sft-data` on the controller.
The [exporter](files/release.py) pins their combined SHA-256.
Use `-e sft_data=/absolute/path` for the same release at another location.
The generator guide is `../../gen-sft-data.md` relative to the Ansible directory.

### Pinned benchmark release

The [benchmark harness](../../../benchmarks/README.md) calls
`release.load_verified(folder)` for all three splits with metadata.
The release helper checks the combined SHA-256 before and after loading.
From the Ansible directory, verify a private release and print only counts
and hashes with the following command.

```sh
python3 -B roles/sft/files/release.py /absolute/folder
```

An optional second argument names an existing private directory for new
message-only training and validation files. Test answers and source metadata
stay out of those files. Keep both directories outside Git.

## Examples

[The format validator](files/data.py) checks split groups, metadata, chat order
and common secret patterns. The pinned dataset has one plain user question
and one assistant answer per line. Knowledge rows record `concept`, `task_type`,
`split_group` and a nonempty `sources` list with source and locator strings.
The shared validator also handles legacy incidents. The Flash exporter keeps
only the two messages in each training and validation row.

| Split | Rows | Groups | Use |
|---|---:|---:|---|
| Training | 992 | 322 | One pass, 62 updates of 16 examples |
| Validation | 166 | 65 | Validation loss over 30,393 supervised tokens after the pass |
| Test | 167 | 68 | Held out on the controller |

The native Tekken processor renders a low-effort empty thinking block and
supervises the assistant suffix through the end token. The CPU check verifies
the exact answer, the prompt mask and the shifted next-token labels.
Inputs use 1,024 positions after shifting. Overlong examples fail the check.
Ten extra validation slots have no supervised labels so all 16 ranks participate
without weighting any examples twice.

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
