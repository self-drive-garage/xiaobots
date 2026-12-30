"""Encode staged chats for NeMo and verify the completed run on rank zero."""

import argparse
import json
import math
from pathlib import Path

DATA = Path("/data")
ROWS = {"train": 992, "validation": 166}
SUPERVISED = {"train": 205451, "validation": 31666}
RANKS = 16
EPOCH_STEPS = ROWS["train"] // RANKS
TOTAL_STEPS = 5 * EPOCH_STEPS
# NeMo numbers completed updates from zero. The baseline has no checkpoint.
STEPS = [-1] + sorted(set(range(9, TOTAL_STEPS, 10)) | set(range(EPOCH_STEPS - 1, TOTAL_STEPS, EPOCH_STEPS)))
PROMPT = '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]'


def checkpoint_name(step):
    return f"epoch_{step // EPOCH_STEPS}_step_{step}"


def read_examples(split):
    """Keep Unicode separators inside strings, as in the release loader."""
    expected = ROWS[split]
    with (DATA / f"{split}.jsonl").open(encoding="utf-8") as stream:
        lines = list(stream)
    if len(lines) != expected:
        raise ValueError(f"{split} needs {expected} rows, got {len(lines)}")

    examples = []
    for number, line in enumerate(lines, 1):
        row = json.loads(line)
        messages = row.get("messages") if isinstance(row, dict) else None
        if (
            not isinstance(messages, list)
            or set(row) != {"messages"}
            or any(not isinstance(m, dict) or set(m) != {"role", "content"} for m in messages)
            or [m["role"] for m in messages] != ["user", "assistant"]
            or any(not isinstance(m["content"], str) or not m["content"].strip() for m in messages)
        ):
            raise ValueError(f"{split} line {number} needs one plain user and assistant pair")
        examples.append({"conversation": messages})
    return examples


def check_turn(tokenizer, messages, ids, labels, where):
    """Match the independent Tekken audit against the actual NeMo encoding."""
    [marker], eos = tokenizer.assistant_turn_markers()
    if len(ids) > 1025 or ids.count(marker) != 1 or ids.count(eos) != 1 or ids[-1] != eos:
        raise ValueError(f"{where} has an invalid length or turn boundary")
    start = ids.index(marker) + 1
    question, answer = (m["content"] for m in messages)
    if tokenizer.decode(ids[:start], skip_special_tokens=False) != f"{PROMPT}{question}[/INST]":
        raise ValueError(f"{where} failed the prompt round trip")
    if (
        labels != [-100] * start + ids[start:]
        or tokenizer.decode(ids[start:], skip_special_tokens=False) != f"[THINK][/THINK]{answer}</s>"
    ):
        raise ValueError(f"{where} failed the assistant mask or answer round trip")


def load_rows(split, tokenizer):
    """NeMo passes the NemoChonkProcessor to factories with a tokenizer argument."""
    import torch
    from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapper

    examples = read_examples(split)
    # A single attempt prevents the wrapper from substituting another row on error.
    encoded = PreTokenizedDatasetWrapper(examples, tokenizer, max_retries=1, inject_fake_images=False)
    rows = []
    for index, example in enumerate(examples):
        sample = encoded[index]
        ids = sample["input_ids"].tolist()
        labels = sample["labels"].tolist()
        check_turn(tokenizer, example["conversation"], ids, labels, f"{split} line {index + 1}")
        rows.append(sample)

    # Mask the extra slots needed to distribute validation evenly across ranks.
    if split == "validation":
        for _ in range(-len(rows) % RANKS):
            rows.append({**rows[0], "labels": torch.full_like(rows[0]["labels"], -100)})
    return rows


def check_count(split, count, where):
    expected = SUPERVISED[split]
    if type(count) is not int or count != expected:
        raise ValueError(f"Expected {expected} supervised {split} tokens {where}, got {count!r}")


def check_metrics(metrics, step):
    loss = metrics.get("val_loss")
    if type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
        raise ValueError(f"Invalid validation loss at step {step}")
    check_count("validation", metrics.get("num_label_tokens"), f"at step {step}")


def check_adapter(path, config):
    """Reload the pinned NeMo PEFT export on CPU without materializing the base model."""
    import torch
    from safetensors import SafetensorError, safe_open

    targets = config.get("target_modules")
    if (
        config.get("peft_type") != "LORA" or config.get("r") != 256 or config.get("lora_alpha") != 512
        or config.get("use_dora") or config.get("modules_to_save") or config.get("target_parameters")
        or not isinstance(targets, list) or not targets
        or any(not isinstance(t, str) or not t.startswith(("model.language_model.", "mtp."))
               or not t.endswith("_proj") for t in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ValueError("Unexpected Flash LoRA configuration")

    keys = {f"base_model.model.{target}.lora_{side}.weight" for target in targets for side in ("A", "B")}
    changed = False
    try:
        with safe_open(path, framework="pt", device="cpu") as weights:
            if set(weights.keys()) != keys:
                raise ValueError("LoRA tensors differ from the configured projection pairs")
            for target in targets:
                prefix = f"base_model.model.{target}"
                a, b = (weights.get_tensor(f"{prefix}.lora_{side}.weight") for side in ("A", "B"))
                if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != config["r"] or b.shape[1] != config["r"]
                        or not a.shape[1] or not b.shape[0] or a.dtype != b.dtype
                        or not a.is_floating_point() or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
                    raise ValueError(f"Invalid LoRA tensor shape, dtype or values for {target}")
                # NeMo initializes B to zero. Check for an effective decoder update
                # without constructing a full dense projection for every matrix.
                if not changed and target.startswith("model.language_model.") and b.any():
                    changed = any((block.float() @ a.float()).any() for block in b.split(64))
    except SafetensorError as exc:
        raise ValueError("Cannot reload LoRA tensors") from exc
    if not changed:
        raise ValueError("LoRA checkpoint has no nonzero decoder update")


def read_log(root, name, steps):
    log = root / f"{name}.jsonl"
    if log.is_symlink() or not log.is_file():
        raise ValueError(f"Missing or symlinked {name} log")
    rows = []
    with log.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid {name} JSON at line {line_no}") from exc
            if not isinstance(row, dict) or type(row.get("step")) is not int:
                raise ValueError(f"Invalid {name} step at line {line_no}")
            rows.append(row)
    if [row["step"] for row in rows] != list(steps):
        raise ValueError(f"Missing, repeated or out-of-order {name} steps")
    return rows


def check_training(root, steps=TOTAL_STEPS):
    """Check the completed prefix before publication and every epoch total reached."""
    labels = 0
    for row in read_log(root, "training", range(steps)):
        step = row["step"]
        epoch = step // EPOCH_STEPS
        if type(row.get("epoch")) is not int or row["epoch"] != epoch:
            raise ValueError(f"Invalid training epoch at step {step}")
        for key in ("loss", "grad_norm"):
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid training {key} at step {step}")
        count = row.get("num_label_tokens")
        if type(count) is not int or count <= 0:
            raise ValueError(f"Invalid training label count at step {step}")
        labels += count
        if (step + 1) % EPOCH_STEPS == 0:
            check_count("train", labels, f"in epoch {epoch}")
            labels = 0


def selection(root, step):
    """Choose the earliest minimum from the validated prefix, excluding the baseline."""
    if type(step) is not int or step not in STEPS[1:]:
        raise ValueError("Unexpected checkpoint step")
    check_training(root, step + 1)
    validation = read_log(root, "validation", STEPS[:STEPS.index(step) + 1])
    for row in validation:
        check_metrics(row, row["step"])
    best = min(validation[1:], key=lambda row: row["val_loss"])["step"]
    return {"latest": validation[-1]["step"], "best": best}


def verify_run(root, expected_tokens):
    """Verify all five epochs and return the best validated adapter for export."""
    check_count("validation", expected_tokens, "for this release")
    manifest = root / "retained.json"
    if root.is_symlink() or manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Missing or symlinked checkpoint manifest")
    expected = selection(root, TOTAL_STEPS - 1)
    retained = json.loads(manifest.read_text(encoding="utf-8"))
    if retained != expected or any(type(v) is not int for v in retained.values()):
        raise ValueError("Retained checkpoints disagree with validation scores")
    checkpoints = {root / checkpoint_name(step) for step in expected.values()}
    if set(root.glob("epoch_*")) != checkpoints:
        raise ValueError("Missing or unexpected retained LoRA checkpoint")
    for checkpoint in sorted(checkpoints):
        model = checkpoint / "model"
        adapter = model / "adapter_model.safetensors"
        config = model / "adapter_config.json"
        if (any(path.is_symlink() for path in (checkpoint, model, adapter, config))
                or not adapter.is_file() or not config.is_file()):
            raise ValueError(f"Missing or symlinked LoRA output in {checkpoint.name}")
        metadata = json.loads(config.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("Malformed LoRA configuration")
        check_adapter(adapter, metadata)
    return root / checkpoint_name(expected["best"]) / "model" / "adapter_model.safetensors"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-run", nargs=2, metavar=("CHECKPOINTS", "LABEL_TOKENS"))
    args = parser.parse_args()
    if args.verify_run:
        root, expected = args.verify_run
        print(verify_run(Path(root), int(expected)).parent.parent.name)
        return

    import torch
    import yaml
    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.recipes._typed_config import RecipeConfig

    recipe = yaml.safe_load(Path(__file__).with_name("recipe.yaml").read_text(encoding="utf-8"))
    keys = ("processor", "dataset", "dataloader", "validation_dataset", "validation_dataloader")
    cfg = RecipeConfig(ConfigNode({key: recipe[key] for key in keys}))
    for split, source in (("train", cfg.vlm_dataloader), ("validation", cfg.vlm_validation_dataloader)):
        loader = source.build(
            pretrained_model_name_or_path=cfg.processor.pretrained_model_name_or_path,
            dp_rank=0, dp_world_size=RANKS, batch_size=1,
        ).dataloader
        rows = loader.dataset
        if len(rows) != len(loader) * RANKS or len(rows) != ROWS[split] + (-ROWS[split] % RANKS):
            raise ValueError(f"{split} has an unexpected number of examples per rank")
        supervised = 0
        for i, row in enumerate(rows):
            batch = loader.collate_fn([row])
            labels = batch["labels"][0]
            original = row["labels"][1:]
            # The collator pads before shifting, so a short input still
            # includes its EOS, followed by masked padding.
            keep = min(len(row["input_ids"]), 1024)
            if (
                len(labels) != 1024
                or not torch.equal(labels[:len(original)], original)
                or (labels[len(original):] != -100).any()
                or not torch.equal(batch["input_ids"][0, :keep], row["input_ids"][:keep])
                or not torch.equal(batch["attention_mask"][0, :keep], row["attention_mask"][:keep])
                or batch["attention_mask"][0, keep:].any()
            ):
                raise ValueError(f"{split} line {i + 1} failed the next-token batch check")
            supervised += (labels != -100).sum().item()
        check_count(split, supervised, "before training")
        print(json.dumps({
            "split": split, "rows": ROWS[split], "padding_rows": len(rows) - ROWS[split],
            "longest": max(len(row["input_ids"]) for row in rows), "supervised": supervised,
        }))


if __name__ == "__main__":
    main()
