"""Validate and checkpoint Flash on two hosts with independent local disks."""

import json
import logging
import os
import shutil
from pathlib import Path

from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM

from check_tokens import EPOCH_STEPS, STEPS, check_metrics, checkpoint_name, selection

LOGS = ("training.jsonl", "validation.jsonl")


def publish(root, retained):
    # Only the coordinator writes this pointer, after BOTH filesystems have
    # finished the checkpoint. Keep the previous pair until its replacement is durable.
    temp = root / ".retained.tmp"
    with temp.open("w", encoding="utf-8") as f:
        json.dump(retained, f)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(root / "retained.json")
    fd = os.open(root, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_and_prune(root, device):
    """Both hosts use the coordinator's exact pair, even after an interrupted save."""
    import torch
    import torch.distributed as dist

    pair = torch.empty(2, device=device, dtype=torch.int64)
    if dist.get_rank() == 0:
        state = json.loads((root / "retained.json").read_text(encoding="utf-8"))
        latest = state["latest"]
        if (type(latest) is not int or type(state["best"]) is not int or latest not in STEPS[1:]
                or selection(root / checkpoint_name(latest), latest) != state):
            raise ValueError("Invalid checkpoint selection")
        pair[0], pair[1] = latest, state["best"]
    dist.broadcast(pair, src=0)
    latest, best = pair.tolist()
    if int(os.environ["LOCAL_RANK"]) == 0:
        # Only this run's generated step directories can be pruned. A previous
        # interruption may have left an unpublished directory for the next save.
        for step in STEPS[1:]:
            path = root / checkpoint_name(step)
            if step not in (latest, best) and path.is_dir():
                shutil.rmtree(path)
    dist.barrier()
    return latest, best


class ValidationRecipe(FinetuneRecipeForVLM):
    def log_val_metrics(self, log_data):
        check_metrics(log_data.metrics, log_data.step)
        super().log_val_metrics(log_data)
        self.metric_logger_valid.flush()

    def _run_validation_loader(self, *, step=None):
        metrics = super()._run_validation_loader(step=step)
        if "val_loss" not in metrics:
            raise ValueError("Missing validation loss")
        return metrics

    def run_train_validation_loop(self):
        if self.step_scheduler.step == 0:
            self._run_validation_loader(step=-1)
        return super().run_train_validation_loop()

    def save_checkpoint(self, epoch, step, train_loss, val_loss=None, best_metric_key="default"):
        import torch
        import torch.distributed as dist
        from rank_state import save_rank

        if step not in STEPS[1:] or epoch != step // EPOCH_STEPS or not val_loss:
            raise ValueError("A scheduled validation is required for every checkpoint")
        root = Path(self.checkpointer.config.checkpoint_dir)
        path = root / checkpoint_name(step)
        self.metric_logger_train.flush()
        if int(os.environ["LOCAL_RANK"]) == 0:
            path.mkdir(parents=True, exist_ok=False)
        dist.barrier()
        # NeMo's shared-filesystem optimizer format cannot be used across the
        # two local disks. Each rank owns its restart state on its original host.
        save_rank(self, path / f"rank_{dist.get_rank()}.pt", step)
        dist.barrier()
        torch.cuda.empty_cache()
        self.checkpointer.save_model(self.model_parts, str(path), peft_config=self.peft_config)
        self.checkpointer.async_wait()
        dist.barrier()
        if dist.get_rank() == 0:
            for name in LOGS:
                shutil.copyfile(root / name, path / name)
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                if not (path / "model" / name).is_file():
                    raise ValueError(f"Missing PEFT output {name}")
            publish(root, selection(path, step))
        latest, best = sync_and_prune(root, self.dist_env.device)
        if dist.get_rank() == 0:
            logging.info("Checkpoint committed after update %d, best update %d", latest + 1, best + 1)
        torch.cuda.empty_cache()

    def load_checkpoint(self, restore_from=None):
        import torch.distributed as dist
        from rank_state import load_rank

        root = Path(self.checkpointer.config.checkpoint_dir)
        mode = os.environ["FLASH_START"]
        if restore_from or mode not in ("fresh", "resume"):
            raise ValueError("Use the Flash launcher for fresh runs and explicit resumes")
        if mode == "fresh":
            if (root / "retained.json").exists():
                raise ValueError("Refusing to overwrite an existing run")
            return
        latest, _ = sync_and_prune(root, self.dist_env.device)
        path = root / checkpoint_name(latest)
        load_rank(self, path / f"rank_{dist.get_rank()}.pt", latest)
        dist.barrier()
        if dist.get_rank() == 0:
            # The append-mode loggers are already open. Rewrite their existing
            # inodes so no rows from uncommitted work survive a restart.
            for name in LOGS:
                shutil.copyfile(path / name, root / name)
            logging.info("Resumed all ranks after update %d", latest + 1)
        dist.barrier()
