"""Run inside the pinned trainer with the recipe on PYTHONPATH. Uses CPU and synthetic rows."""

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.training.rng import StatefulRNG
from nemo_automodel.recipes._typed_config import RecipeConfig
from check_tokens import STEPS, checkpoint_name
from validation_recipe import ValidationRecipe


def loader(length, shuffle):
    data = list(range(length))
    sampler = DistributedSampler(data, num_replicas=16, rank=0, shuffle=shuffle)
    return StatefulDataLoader(data, sampler=sampler, num_workers=1, batch_size=1)


def build(root, mode):
    os.environ.update(FLASH_START=mode, LOCAL_RANK="0")
    cfg = RecipeConfig(ConfigNode(yaml.safe_load(Path("recipe.yaml").read_text())))
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    train, val = loader(992, True), loader(176, False)
    steps = cfg.step_scheduler.build(train, 16, 1)
    assert steps.max_steps == 310
    scheduler = cfg.lr_scheduler.build([opt], steps)
    logger = SimpleNamespace(flush=lambda: None)

    def export(parts, path, peft_config):
        folder = Path(path) / "model"
        folder.mkdir()
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            (folder / name).write_bytes(b"test")

    ckpt = SimpleNamespace(config=SimpleNamespace(checkpoint_dir=root), save_model=export, async_wait=lambda: None)
    recipe = SimpleNamespace(
        optimizer=[opt], model_parts=[model], step_scheduler=steps, dataloader=train, val_dataloader=val,
        lr_scheduler=scheduler, rng=StatefulRNG(seed=1234, ranked=True), checkpointer=ckpt, peft_config=None,
        metric_logger_train=logger, dist_env=SimpleNamespace(device="cpu"),
    )
    ValidationRecipe.load_checkpoint(recipe)
    return recipe


def log(root, name, **record):
    with (root / f"{name}.jsonl").open("a") as f:
        print(json.dumps(record), file=f)


def simulate(root, mode, stop):
    recipe = build(root, mode)
    sched = recipe.step_scheduler
    if mode == "fresh":
        log(root, "validation", step=-1, val_loss=0.1, num_label_tokens=31666)
    seen = []
    for epoch in sched.epochs:
        sched.set_epoch(epoch)
        for batch, in sched:
            step = sched.step
            assert step // 62 == epoch
            seen.append((step, epoch, batch.item()))
            model, opt = recipe.model_parts[0], recipe.optimizer[0]
            opt.zero_grad()
            model(torch.tensor([[batch.item(), 1.0]])).sum().backward()
            opt.step()
            recipe.lr_scheduler[0].step(1)
            assert recipe.lr_scheduler[0].num_steps == step + 1
            count = 3300 if step % 62 < 61 else 4151
            log(root, "training", step=step, epoch=epoch, num_label_tokens=count, loss=2, grad_norm=1)
            assert sched.is_ckpt_step == sched.is_val_step == (step in STEPS)
            if sched.is_ckpt_step:
                assert len(list(recipe.val_dataloader)) == 11
                loss = 1 + abs(step - 19)
                log(root, "validation", step=step, val_loss=loss, num_label_tokens=31666)
                ValidationRecipe.save_checkpoint(recipe, epoch, step, 2, {"val_loss": loss})
                if step == stop:
                    return seen, model.state_dict()
    raise AssertionError("Expected checkpoint was never reached")


def main():
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        dist.init_process_group("gloo", init_method=f"file://{tmp}/init", world_size=1, rank=0)
        try:
            full, resumed = tmp / "whole", tmp / "restart"
            full.mkdir()
            resumed.mkdir()
            torch.manual_seed(23)
            expected, weights = simulate(full, "fresh", 69)
            torch.manual_seed(23)
            a, _ = simulate(resumed, "fresh", 9)
            log(resumed, "training", step=10)  # An interruption after the published save.
            (resumed / checkpoint_name(19)).mkdir()
            b, _ = simulate(resumed, "resume", 61)
            c, actual = simulate(resumed, "resume", 69)
            assert expected == a + b + c
            torch.testing.assert_close(weights, actual, rtol=0, atol=0)
            assert json.loads((resumed / "retained.json").read_text()) == {"latest": 69, "best": 19}
            assert {p.name for p in resumed.glob("epoch_*")} == {checkpoint_name(i) for i in (19, 69)}
            print("Exact continuation after updates 10 and 62, with best and latest retained.")
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
