# Multimodal supervised fine-tuning

The [reader](multimodal.py) accepts text, up to two ordered images and tool turns in a
`xiaobots-marine-v2` release. The candidate [recipe](multimodal_recipe.py) uses the Flash tokenizer
and model interfaces. Other architectures require their own processor and label checks.

## Check a release on CPU

From the repository root, set `DATASET` to the external release directory, `PIN` to its independently
reviewed manifest SHA-256, `FLASH_TEKKEN` to a compatible tokenizer file and `DIGESTS` to a new file
outside the checkout. These commands verify inputs and simulate batching without starting training.

```sh
S=training/agent/sft
python3 -B "$S/multimodal.py" check "$DATASET" "$PIN" \
  --tekken "$FLASH_TEKKEN" --check-batches --write-digests "$DIGESTS"
python3 -B "$S/multimodal.py" preflight --config "$S/multimodal.yaml" \
  --root "$DATASET" --sha256 "$PIN" --tekken "$FLASH_TEKKEN" --digests "$DIGESTS"
```

The full check verifies hashes, group separation, image dimensions and conversation structure.
It checks token and label round trips and batches on CPU. Use Python with Pillow, NumPy, OpenCV,
mistral-common, tiktoken, PyTorch and PyYAML. The trainer references mistral-common 1.13.0 and
tiktoken 0.12.0. If versions differ, compare the recorded digests on the target runtime. They cover
row IDs, token IDs and labels in split order. Treat a digest mismatch as a reason to stop.

Preflight uses the training and validation splits. It checks sequence limits and simulates the
configured rank assignment, including masked padding in the last batch. It reports token counts,
longest sequence, padding and expected updates. Keep test inputs and grading records outside
training. Do not commit data, generated artifacts or model files.

The [example configuration](multimodal.yaml) leaves the release pin unset. Before use, copy the
configuration, replace the placeholder and set local paths. Adapter size, schedule, batching,
validation and checkpoint intervals are configurable. Length ordering reduces padding. A numeric
`pad_to` selects a fixed length. Validation reports conversation and token averages by track.
The recipe retains the best post-update checkpoint and the latest checkpoint.

## Not proven on this machine

CPU tests use stand-ins for NeMo AutoModel. Verify configuration compatibility, the vision forward
pass, loss scaling, GPU memory, distributed batch shapes, checkpoint restore on separate disks,
resume position, adapter merge and live serving on the target stack. The example does not launch a job.
See the [benchmark](../benchmark/MULTIMODAL.md) for offline scoring checks.
