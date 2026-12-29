"""Teach a model the shared examples, and keep the result only if it beats the untouched model.

    train.py prepare RUN    Encode every example and check the model's files. Needs no GPU.
    train.py train RUN      Train, save, load the saved result again and score it.

RUN is a folder with settings.json and data/. The first step adds samples.json, the second adds the
candidate and report.json. Both models use this file; only their chat format and arithmetic differ.
"""
import gc
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import torch

import chat
import data

BATCH_TOKENS = 8192  # Short sequences share a batch up to this size, padding included.


def parts_of(name):
    """The model and chat format to use. Imported on demand, because each model needs its own libraries."""
    if name == "deepseek":
        from deepseek import DeepSeek
        return DeepSeek, chat.DeepSeekChat
    from qwen import Qwen
    return Qwen, chat.QwenChat


def read(path):
    return json.loads(path.read_text())


def prepare(run):
    settings, problems, samples = read(run / "settings.json"), [], {}
    try:
        splits = data.load(run / "data")
    except data.DataError as error:
        raise SystemExit(str(error)) from None
    Model, Chat = parts_of(settings["model"])
    encoder = Chat(settings["model_path"])
    for split, rows in splits.items():
        samples[split] = []
        for line, row in enumerate(rows, 1):
            try:
                samples[split] += [{"line": line, **s} for s in chat.encode(encoder, row, settings["max_tokens"])]
            except ValueError as error:
                problems.append(f"{split}.jsonl line {line}: {error}")
    if problems:
        raise SystemExit("\n".join(problems))
    needed = Model.check(settings["model_path"], encoder.tokenizer, [s["ids"] for rows in samples.values() for s in rows])
    free = shutil.disk_usage(run).free - settings["reserve_gib"] * 2**30
    if free < needed:
        raise SystemExit(f"The candidate needs {needed / 1e9:.0f} GB of disk space, and only {max(free, 0) / 1e9:.0f} GB are free besides the reserve")
    (run / "samples.json").write_text(json.dumps(samples))
    for split, rows in samples.items():
        print(f"{split}: {len(rows)} sequences, {sum(len(s['ids']) for s in rows)} tokens, {sum(map(learned, rows))} learned, "
              f"longest {max(len(s['ids']) for s in rows)}")
    shortest = min(samples["train"], key=lambda s: len(s["ids"]))
    start = next(i for i, label in enumerate(shortest["labels"]) if label != chat.IGNORE)
    print(f"The model reads:\n{encoder.tokenizer.decode(shortest['ids'][:start])}")
    print(f"and learns to write:\n{encoder.tokenizer.decode(shortest['ids'][start:])}")


def learned(sample):
    return sum(label != chat.IGNORE for label in sample["labels"])


def batches(samples):
    """Put sequences of similar length together. The longest one comes last."""
    groups = []
    for sample in sorted(samples, key=lambda s: len(s["ids"])):
        if groups and (len(groups[-1]) + 1) * len(sample["ids"]) <= BATCH_TOKENS:
            groups[-1].append(sample)
        else:
            groups.append([sample])
    return groups


def losses(model, group):
    """The loss of every learned token, one tensor per sequence."""
    longest = max(len(s["ids"]) for s in group)
    padded = lambda key, value: torch.tensor([s[key] + [value] * (longest - len(s[key])) for s in group])
    return model.losses(padded("ids", 0), padded("labels", chat.IGNORE)).split([learned(s) for s in group])


@torch.no_grad()
def score(model, samples):
    """The total loss and the number of learned tokens of each example, by line."""
    totals = {}
    for group in batches(samples):
        for sample, loss in zip(group, losses(model, group)):
            total = totals.setdefault(sample["line"], [0.0, 0])
            total[0] += loss.sum().item()
            total[1] += len(loss)
    return dict(sorted(totals.items()))


def mean(totals):
    return sum(loss for loss, _ in totals.values()) / sum(count for _, count in totals.values())


@torch.no_grad()
def gap_to_server(model, samples, reference):
    """How far this copy of the model is from the live server, in nats per token."""
    gaps = []
    for entry in reference:
        mine = losses(model, [samples["validation"][entry["sample"]]])[0].tolist()
        gaps += [abs(a - b) for a, b in zip(mine, entry["losses"], strict=True)]
    return sum(gaps) / len(gaps)


def check_gradients(parameters, first_step):
    """Every adapter must learn. The `a` halves cannot do so in the first step, while the `b` halves are zero."""
    for name, p in parameters.items():
        if p.grad is None or not p.grad.isfinite().all() or not (p.grad.any() or (first_step and name.endswith(".a"))):
            raise RuntimeError(f"{name} did not get a usable gradient")


def clip(parameters):
    """Shorten the gradient to a length of 1 if it is longer. Return the length it had. Parts on different GPUs meet on the host."""
    length = math.hypot(*(p.grad.norm().item() for p in parameters))
    for p in parameters:
        p.grad *= min(1, 1 / (length + 1e-6))
    return length


def learn(model, samples, settings, log):
    """Train on the training split. Return the adapters of the best epoch, or None if no epoch beat the start."""
    parameters, rows = model.parameters(), samples["train"]
    size, epochs = settings["examples_per_step"], settings["epochs"]
    optimizer = torch.optim.AdamW(parameters.values(), settings["learning_rate"], weight_decay=0)
    best, best_epoch, state = mean(score(model, samples["validation"])), 0, None
    log(f"validation loss {best:.4f} before training", validation=best)
    if best > settings["max_start_loss"]:
        raise SystemExit("A working model scores far better than that, so something is wrong with this copy of the model or with the examples")
    largest = max(batches(rows), key=lambda group: len(group) * len(group[-1]["ids"]))
    sum(loss.sum() for loss in losses(model, largest)).backward()  # Fail now if a batch does not fit into memory.
    optimizer.zero_grad()
    step, steps = 0, epochs * math.ceil(len(rows) / size)
    for epoch in range(1, epochs + 1):
        order = random.Random(f"{settings['seed']}/{epoch}").sample(rows, len(rows))
        for start in range(0, len(order), size):
            chosen, total = order[start:start + size], 0.0
            count = sum(map(learned, chosen))
            for group in batches(chosen):
                loss = sum(loss.sum() for loss in losses(model, group)) / count
                loss.backward()
                total += loss.item()
            check_gradients(parameters, step == 0)
            norm = clip(parameters.values())
            step += 1
            warmup = max(1, steps // 10)
            rate = settings["learning_rate"] * min(step / warmup, (1 + math.cos(math.pi * (step - warmup) / (steps + 1 - warmup))) / 2)
            optimizer.param_groups[0]["lr"] = rate
            optimizer.step()
            optimizer.zero_grad()
            log(f"epoch {epoch} step {step}/{steps}: loss {total:.4f}, gradient {norm:.3g}, rate {rate:.2g}", step=step, loss=total)
        loss = mean(score(model, samples["validation"]))
        log(f"validation loss {loss:.4f} after epoch {epoch}", validation=loss)
        if loss < best:
            best, best_epoch, state = loss, epoch, {name: p.detach().cpu().clone() for name, p in parameters.items()}
        elif epoch - best_epoch == 2:
            break
    return state


def train(run):
    settings, samples, started, history = read(run / "settings.json"), read(run / "samples.json"), time.monotonic(), []

    def log(text, **numbers):
        print(f"[{(time.monotonic() - started) / 60:6.1f} min] {text}", flush=True)
        if numbers:
            history.append(numbers)

    Model, Chat = parts_of(settings["model"])
    path, devices, tokenizer = settings["model_path"], settings["devices"], Chat(settings["model_path"]).tokenizer
    torch.manual_seed(settings["seed"])
    model = Model(path, tokenizer, devices, settings["rank"], settings["seed"])
    log(f"{settings['model']} is loaded")
    report = {"settings": settings, "dataset": data.digest(run / "data"), "history": history, "candidate": None}
    if (run / "reference.json").exists():
        report["gap_to_server"] = gap = gap_to_server(model, samples, read(run / "reference.json"))
        log(f"the live server differs by {gap:.4f} nats per token")
        if gap > settings["max_gap_to_server"]:
            raise SystemExit("This copy of the model does not behave like the live server, so training it would teach the wrong model")

    state = learn(model, samples, settings, log)
    if state:
        validation = [h["validation"] for h in history if "validation" in h]
        with torch.no_grad():
            for name, p in model.parameters().items():
                p.copy_(state[name])
            unfinished = run / f"{Model.output}.unfinished"
            log("saving the best epoch")
            model.save(unfinished)
            for name, p in model.parameters().items():
                if name.endswith(".b"):
                    p.zero_()
        before = score(model, samples["test"])
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model = Model.saved_candidate(path, unfinished, tokenizer, devices)
        again = mean(score(model, samples["validation"]))
        log(f"validation loss {again:.4f} after loading the saved candidate")
        if abs(again - min(validation)) > 0.1 * (validation[0] - min(validation)):
            raise SystemExit("The saved candidate does not behave like the trained model")
        after = score(model, samples["test"])
        unfinished.rename(run / Model.output)
        report["candidate"] = str(run / Model.output)
        report["test"] = {
            "before": mean(before), "after": mean(after), "examples": len(after),
            "improved": sum(after[line][0] < before[line][0] for line in after),
        }
        log("test loss {before:.4f} before, {after:.4f} after; better on {improved} of {examples} examples".format(**report["test"]))
        log(f"the candidate is in {report['candidate']}")
    else:
        log("no epoch beat the untouched model, so there is no candidate")
    report["minutes"] = (time.monotonic() - started) / 60
    report["peak_gib"] = [torch.cuda.max_memory_allocated(d) / 2**30 for d in devices if d.startswith("cuda")]
    (run / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    {"prepare": prepare, "train": train}[sys.argv[1]](Path(sys.argv[2]))
