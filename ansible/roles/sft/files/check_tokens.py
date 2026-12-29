"""Encode the staged chats identically in the offline check and NeMo training."""

import json
from pathlib import Path

import torch
import yaml
from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapper

DATA = Path("/data")
ROWS = {"train": 992, "validation": 166}
RANKS = 16


def load_rows(split, tokenizer):
    """NeMo passes the NemoChonkProcessor to factories with a tokenizer argument."""
    expected = ROWS[split]
    lines = (DATA / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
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


def main():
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
