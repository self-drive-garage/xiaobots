"""Encode staged chats for NeMo and verify the completed run on rank zero."""

import argparse
import json
import math
from pathlib import Path

DATA = Path("/data")
ROWS = {"train": 992, "validation": 166}
RANKS = 16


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
        messages = row["messages"]
        if (
            set(row) != {"messages"}
            or [m["role"] for m in messages] != ["user", "assistant"]
            or any(set(m) != {"role", "content"} or not m["content"].strip() for m in messages)
        ):
            raise ValueError(f"{split} line {number} needs one plain user and assistant pair")
        examples.append({"conversation": messages})
    return examples


def load_rows(split, tokenizer):
    """NeMo passes the NemoChonkProcessor to factories with a tokenizer argument."""
    import torch
    from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapper

    examples = read_examples(split)
    # A single attempt prevents the wrapper from substituting another row on error.
    encoded = PreTokenizedDatasetWrapper(examples, tokenizer, max_retries=1, inject_fake_images=False)
    [marker], eos = tokenizer.assistant_turn_markers()
    rows = []
    for index, example in enumerate(examples):
        sample = encoded[index]
        ids = sample["input_ids"].tolist()
        labels = sample["labels"].tolist()
        where = f"{split} line {index + 1}"
        if len(ids) > 1025 or ids.count(marker) != 1 or ids[-1] != eos:
            raise ValueError(f"{where} has an invalid length or turn boundary")
        start = ids.index(marker) + 1
        answer = example["conversation"][-1]["content"]
        if (
            labels != [-100] * start + ids[start:]
            or tokenizer.decode(ids[start:]) != f"[THINK][/THINK]{answer}</s>"
        ):
            raise ValueError(f"{where} failed the assistant mask or answer round trip")
        rows.append(sample)

    # Mask the extra slots needed to distribute validation evenly across ranks.
    if split == "validation":
        for _ in range(-len(rows) % RANKS):
            rows.append({**rows[0], "labels": torch.full_like(rows[0]["labels"], -100)})
    return rows


def verify_run(root, expected_tokens):
    """Check the published adapter and every NeMo validation record on the host."""
    files = list(root.glob("epoch_*/model/adapter_model.safetensors"))
    if len(files) != 1 or not files[0].is_file() or files[0].stat().st_size < 1024:
        raise ValueError("Missing or ambiguous LoRA output")
    with (root / "validation.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    # NeMo logs zero-based optimizer steps. -1 is the pre-update baseline.
    if [row["step"] for row in records] != [-1, 9, 19, 29, 39, 49, 59, 61]:
        raise ValueError("Missing, repeated or out-of-order validation steps")
    for row in records:
        loss = row["val_loss"]
        if type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
            raise ValueError(f"Invalid validation loss at step {row['step']}")
        if row["num_label_tokens"] != expected_tokens:
            raise ValueError(f"Unexpected number of supervised validation tokens at step {row['step']}")
    return files[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-run", nargs=2, metavar=("CHECKPOINTS", "LABEL_TOKENS"))
    args = parser.parse_args()
    if args.verify_run:
        root, expected = args.verify_run
        print(verify_run(Path(root), int(expected)))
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
            if (
                len(labels) != 1024
                or not torch.equal(labels[:len(original)], original)
                or (labels[len(original):] != -100).any()
            ):
                raise ValueError(f"{split} line {i + 1} failed the next-token label check")
            supervised += (labels != -100).sum().item()
        print(json.dumps({
            "split": split, "rows": ROWS[split], "padding_rows": len(rows) - ROWS[split],
            "longest": max(len(row["input_ids"]) for row in rows), "supervised": supervised,
        }))


if __name__ == "__main__":
    main()
