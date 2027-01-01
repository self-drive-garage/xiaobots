"""NeMo AutoModel 5dafb6a recipe for the marine multimodal release on hosts with separate local disks.

Nothing here needs a file system shared between hosts: what all ranks must agree on travels over the
process group. Written against stand-ins for NeMo and never run with it; see MULTIMODAL.md.
"""

import hashlib
import json
import logging
import math
import os
import re
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
from nemo_automodel.components.loggers.metric_logger import MetricsSample
from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
from nemo_automodel.components.training.batch import move_batch_to_device
from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM

from multimodal import TRACKS, conversation_loss, forward_parts, row_count, track_totals, validation_metrics

LOGS = ("training.jsonl", "validation.jsonl")
ADAPTER = ("adapter_model.safetensors", "adapter_config.json")
STEP_FOLDER = re.compile(r"epoch_\d+_step_\d+")
RUN, RETAINED = "marine-run.json", "retained.json"


def world():
    """(rank, number of ranks) of this process; (0, 1) outside a distributed run."""
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def host_lead():
    """True on the one rank of each host that writes that host's shared files."""
    return int(os.environ.get("LOCAL_RANK", 0)) == 0


def barrier():
    if dist.is_initialized():
        dist.barrier()


def world_sum(values, device="cpu"):
    """Sum of a list of numbers over every rank of the run, as a float64 CPU tensor."""
    total = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(total)
    return total.cpu()


def from_first_rank(values, device="cpu"):
    """Rank 0's list of numbers, on every rank."""
    numbers = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.broadcast(numbers, src=0)
    return numbers.tolist()


def same_everywhere(text, device="cpu"):
    """True on every rank when all ranks passed the same text; its SHA-256 is compared with rank 0's."""
    mine = list(hashlib.sha256(text.encode()).digest())
    return not world_sum([mine != [int(byte) for byte in from_first_rank(mine, device)]], device).item()


def fail_everywhere(failed, message, device="cpu"):
    """Raise on every rank when any rank failed, so that no rank waits for one that has stopped."""
    if world_sum([bool(failed)], device).item():
        raise ValueError(message)


def folder(entry):
    return f"epoch_{entry['epoch']}_step_{entry['step']}"


def entry_numbers(entry):
    """[epoch, step, val_loss] of one retained entry. Anything save_checkpoint cannot have written is an error."""
    epoch, step, loss = (entry[key] for key in ("epoch", "step", "val_loss"))
    if not (type(epoch) is type(step) is int and min(epoch, step) >= 0 and type(loss) is float):
        raise ValueError("Not a retained entry")
    return [epoch, step, loss]


def publish(root, name, record):
    """Write one host's JSON record so that a reader sees the old or the new one, never a part."""
    temp = root / f".{name}.tmp"
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(record, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(root / name)


def prune(root, retained):
    """Delete this host's step folders other than the latest and the best."""
    keep = {folder(retained["latest"]), folder(retained["best"])}
    for path in root.iterdir():
        if STEP_FOLDER.fullmatch(path.name) and path.name not in keep and path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)


class ConversationLoss(MaskedCrossEntropy):
    """Apply the same conversation mean to next-token and prediction-depth logits."""

    global_rows = None

    def forward(self, logits, labels, num_label_tokens=None):
        # NeMo still uses num_label_tokens for throughput and diagnostics.
        # This objective divides by the count of real rows across the whole update.
        if not self.global_rows:
            raise ValueError("Conversation loss needs MarineRecipe and a nonempty global batch")
        return conversation_loss(logits, labels, self.global_rows)


class MarineRecipe(FinetuneRecipeForVLM):
    validated = None  # (scheduler step, validation loss) of the newest validation after the baseline.
    retained = None   # {"latest": entry, "best": entry}; an entry is {"epoch", "step", "val_loss"}.

    def log_val_metrics(self, log_data):
        super().log_val_metrics(log_data)
        # Make the untuned baseline and every comparison visible during a short run.
        self.metric_logger_train.flush()
        self.metric_logger_valid.flush()

    def load_checkpoint(self, restore_from=None):
        """Start in a folder that is new on every host, or with MARINE_START=resume continue from the
        latest checkpoint that this recipe retained. Each rank looks only at its own host's folder."""
        if restore_from is not None:
            raise ValueError("MarineRecipe starts a new run, or resumes its own checkpoints with MARINE_START=resume")
        mode = os.environ.get("MARINE_START", "fresh")
        device = self.dist_env.device
        # Ranks that start in different modes would wait for each other in different collectives.
        if not same_everywhere(mode, device) or mode not in ("fresh", "resume"):
            raise ValueError("MARINE_START must be unset or fresh, or resume, and the same on every rank")
        root = Path(self.checkpointer.config.checkpoint_dir)
        if mode == "fresh":
            try:
                root.mkdir(parents=True, exist_ok=True)
                # NeMo may have opened empty JSONL logs just before this hook.
                fresh = not root.is_symlink() and all(
                    path.name in LOGS and not path.is_symlink() and path.is_file() and not path.stat().st_size
                    for path in root.iterdir())
            except OSError:
                fresh = False
            fail_everywhere(not fresh, "Every host needs a new, empty checkpoint folder", device)
            return
        from rank_state import load_rank

        rank, _ = world()
        fail_everywhere(root.is_symlink() or (root / RETAINED).is_symlink(),
                        "Refusing a symlinked checkpoint folder or retention record", device)
        numbers = [math.nan] * 6
        if rank == 0:
            try:
                record = json.loads((root / RETAINED).read_text(encoding="utf-8"))
                numbers = entry_numbers(record["latest"]) + entry_numbers(record["best"])
            except (OSError, ValueError, KeyError, TypeError):
                pass
        numbers = from_first_rank(numbers, device)
        if not all(math.isfinite(number) for number in numbers):
            raise ValueError("Rank 0 has no retained checkpoint to resume from")
        latest, best = ({"epoch": int(epoch), "step": int(step), "val_loss": loss}
                        for epoch, step, loss in (numbers[:3], numbers[3:]))
        if (best["step"] > latest["step"] or best["epoch"] > latest["epoch"]
                or best["val_loss"] > latest["val_loss"] or (best["step"] == latest["step"] and best != latest)):
            raise ValueError("Inconsistent latest and best checkpoint records")
        path = root / folder(latest)
        state = path / f"rank_{rank}.pt"
        # Validate both retained steps and the release on every host before loading or pruning anything.
        for saved in (path, root / folder(best)):
            shard = saved / f"rank_{rank}.pt"
            fail_everywhere(saved.is_symlink() or shard.is_symlink() or not shard.is_file(),
                            f"A rank has no restart state in {saved.name} on its host", device)
            model = saved / "model"
            fail_everywhere(rank == 0 and (model.is_symlink() or any(
                (model / name).is_symlink() or not (model / name).is_file() for name in ADAPTER)),
                f"Missing or unsafe adapter in {saved.name}", device)
        fail_everywhere(any((base / name).is_symlink() for base in (root, path) for name in LOGS),
                        "Refusing a symlinked checkpoint log", device)
        self.retained = {"latest": latest, "best": best}
        self._check_release()
        failure = None
        try:
            load_rank(self, state, latest["step"])
        except Exception as error:  # Every rank stops below; this rank's log keeps the reason.
            failure = error
            logging.error("Rank %d cannot restore %s: %s", rank, state.name, error)
        fail_everywhere(failure is not None, "A rank could not restore its state; its log names the reason", device)
        if host_lead():
            # The append-mode loggers are already open. Rewrite their existing files so that no line of
            # work that was never checkpointed survives.
            for name in LOGS:
                if (path / name).is_file():
                    shutil.copyfile(path / name, root / name)
            prune(root, self.retained)  # A save that was interrupted may have left a newer folder.
        barrier()
        if rank == 0:
            logging.info("Resumed all ranks after update %d", latest["step"] + 1)

    def _check_release(self):
        """Every rank must hold the same pinned release, dealt in the same order to the same number of ranks.
        Each host's first rank records that identity in its own folder; a resumed run must find it again."""
        device = self.dist_env.device
        _, ranks = world()
        train, validation = self.dataloader.dataset, self.val_dataloader.dataset
        run = {"pin": train.pin, "ranks": ranks, "train": train.fingerprint(), "validation": validation.fingerprint()}
        local = train.pin == validation.pin and train.ranks == validation.ranks == ranks
        if not same_everywhere(json.dumps(run, sort_keys=True), device) or world_sum([not local], device).item():
            raise ValueError("Every rank needs the same release pin, row order and number of ranks")
        marker = Path(self.checkpointer.config.checkpoint_dir) / RUN
        known = True
        if host_lead():
            try:
                if self.retained is None:
                    with marker.open("x", encoding="utf-8") as stream:
                        json.dump(run, stream)
                else:
                    known = not marker.is_symlink() and json.loads(marker.read_text(encoding="utf-8")) == run
            except (OSError, ValueError):
                known = False
        fail_everywhere(not known, "A host's checkpoint folder belongs to another release, order or run", device)

    def _check_vision(self):
        # Per-layer sharding needs identical forward counts on every rank.
        # Flash loops over a variable number of images inside its vision tower.
        if (self.cfg.get("distributed.multimodal.frozen_sharding") != "root"
                or not self.cfg.get("distributed.moe.wrap_outer_model")):
            raise ValueError("Mixed image counts need the always-executed outer FSDP root")
        inner = self.model_parts[0].model
        for name in ("vision_tower", "multi_modal_projector"):
            part = getattr(inner, name, None)
            if part is None or any(p.requires_grad for p in part.parameters()):
                raise ValueError(f"Flash requires a present, fully frozen {name}")

    def run_train_validation_loop(self):
        if (self.pp_enabled or self.mesh_context.cp_size != 1 or self.pack_size
                or not isinstance(self.loss_fn, ConversationLoss)):
            raise ValueError("MarineRecipe requires unpacked rows, CP=PP=1 and ConversationLoss")
        self._check_vision()
        self._check_release()
        if self.step_scheduler.step == 0:
            self._run_validation_loader(step=-1)
        self.validated = None  # The baseline is no checkpoint and is never the best one.
        return super().run_train_validation_loop()

    def _run_train_optim_step(self, batches, max_grad_norm=None):
        widths = [batch["labels"].shape[1] for batch in batches]
        local = [sum(row_count(batch["labels"]) for batch in batches),
                 len(widths), sum(widths), sum(width * width for width in widths)]
        rows, count, total, squares = world_sum(local, self.dist_env.device).tolist()
        # In length order one update is one block, padded to one length on every rank.
        if self.dataloader.dataset.order == "length" and count * squares != total * total:
            raise ValueError("One update holds batches of different length: the loader does not deal the "
                             "dataset's blocks, or the collate does not pad to the block")
        self.loss_fn.global_rows = int(rows)
        try:
            # Retain NeMo's FSDP gradient scaling, auxiliary losses and clipping.
            return super()._run_train_optim_step(batches, max_grad_norm)
        finally:
            self.loss_fn.global_rows = None

    @torch.no_grad()
    def _run_validation_epoch(self, val_dataloader):
        model = self.model_parts[0]
        modes = [(module, module.training) for module in model.modules()]
        model.eval()
        totals = torch.zeros(len(TRACKS), 4, dtype=torch.float64)
        try:
            for batch in val_dataloader:
                if "track" not in batch:
                    raise ValueError("The validation loader must collate with tracks: true")
                batch = move_batch_to_device(batch, self.dist_env.device)
                # A padding-only rank still participates in the model's collectives.
                sums, counts = forward_parts(model, batch)
                totals += track_totals(sums, counts, batch["track"])
        finally:
            # Dropout and every other mode-dependent layer go back to what they were.
            for module, training in modes:
                module.training = training
        totals = world_sum(totals.flatten().tolist(), self.dist_env.device).view(len(TRACKS), 4)
        metrics = validation_metrics(totals)
        if (metrics["conversations"] != len(val_dataloader.dataset.rows)
                or not all(math.isfinite(value) for value in metrics.values())):
            raise ValueError("Incomplete or nonfinite marine validation")
        self.validated = (self.step_scheduler.step, metrics["val_loss"])
        metrics.update(lr=self.optimizer[0].param_groups[0]["lr"], mem=torch.cuda.max_memory_allocated() / 1024**3)
        return MetricsSample(step=self.step_scheduler.step, epoch=self.step_scheduler.epoch, metrics=metrics)

    def save_checkpoint(self, epoch, step, train_loss, val_loss=None, best_metric_key="default"):
        """Write this rank's restart state and the adapter on its own host, then keep two step folders per
        host: the latest and the one with the lowest validation loss (the earliest of equals)."""
        from rank_state import save_rank

        if not self.validated or self.validated[0] != self.step_scheduler.step:
            raise ValueError("Every checkpoint needs a validation at the same update (validate_on_checkpoint: true)")
        device = self.dist_env.device
        rank, _ = world()
        root = Path(self.checkpointer.config.checkpoint_dir)
        entry = {"epoch": epoch, "step": step, "val_loss": self.validated[1]}
        path = root / folder(entry)
        self.metric_logger_train.flush()
        if host_lead():
            path.mkdir(parents=True, exist_ok=False)
        barrier()
        # NeMo's own optimizer checkpoint needs a shared file system. Each rank keeps its restart state on
        # the host it runs on.
        save_rank(self, path / f"rank_{rank}.pt", step)
        barrier()
        torch.cuda.empty_cache()
        self.checkpointer.save_model(self.model_parts, str(path), peft_config=self.peft_config)
        self.checkpointer.async_wait()
        barrier()
        fail_everywhere(rank == 0 and not all((path / "model" / name).is_file() for name in ADAPTER),
                        "NeMo wrote no adapter on rank 0's host", device)
        best = self.retained["best"] if self.retained and self.retained["best"]["val_loss"] <= entry["val_loss"] else entry
        retained = {"latest": entry, "best": best}
        if host_lead():
            for name in LOGS:
                if (root / name).is_file():
                    shutil.copyfile(root / name, path / name)
            publish(root, RETAINED, retained)
        barrier()
        # Every host has the new pair before any host deletes an older folder.
        if host_lead():
            prune(root, retained)
        barrier()
        self.retained, self.validated = retained, None
        if rank == 0:
            logging.info("Checkpoint kept after update %d, lowest validation loss after update %d",
                         step + 1, best["step"] + 1)
        torch.cuda.empty_cache()
