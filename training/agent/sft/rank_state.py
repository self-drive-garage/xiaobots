"""Synchronous, same-topology Flash LoRA restart state, one file per global rank."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _snapshot(tensor):
    # Avoid serializing a DTensor process group or an entire backing storage.
    return _local(tensor.detach()).to("cpu", copy=True, memory_format=torch.contiguous_format)


def _layout(param):
    layout = (tuple(param.shape), tuple(_local(param).shape), str(param.dtype))
    if isinstance(param, DTensor):
        layout += (param.device_mesh.mesh.tolist(), tuple(map(str, param.placements)))
    return layout


def _identity(recipe, step):
    if type(step) is not int or step < 0:
        raise ValueError("Expected a completed zero-based step")
    model, = recipe.model_parts
    optimizer, = recipe.optimizer
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    names = {id(p): name for name, p in params.items()}
    order = [[names[id(p)] for p in group["params"]] for group in optimizer.param_groups]
    if not params or sorted(name for group in order for name in group) != sorted(params):
        raise ValueError("Optimizer must cover each trainable parameter exactly once")
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    identity = dict(version=1, rank=rank, world=world, step=step, order=order,
                    layout={name: _layout(p) for name, p in params.items()})
    return params, optimizer, identity


@torch.no_grad()
def save_rank(recipe, path: Path, step: int):
    params, optimizer, identity = _identity(recipe, step)
    cursor = recipe.step_scheduler.state_dict()
    # NeMo checkpoints inside the yielded step, before its iterator increments.
    if cursor["step"] != step + 1:
        raise ValueError("Wrong next step in scheduler state")
    opt = optimizer.state_dict()
    # AdamW creates moments lazily. Preserve unused parameters without inventing state.
    opt["state"] = {
        index: {field: _snapshot(value) for field, value in state.items()}
        for index, state in opt["state"].items()
        if state
    }
    if not opt["state"]:
        raise ValueError("Missing AdamW moments after a completed step")
    state = dict(
        identity=identity,
        weights={name: _snapshot(p) for name, p in params.items()},
        optimizer=opt,
        initialized=sorted(opt["state"]),
        schedulers=[s.state_dict() for s in recipe.lr_scheduler],
        cursor=cursor,
        train=recipe.dataloader.state_dict(),
        validation=recipe.val_dataloader.state_dict(),
        rng=recipe.rng.state_dict(),
    )
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            torch.save(state, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        # Refuse to publish an unreadable loader or RNG snapshot. Mapping the
        # file checks the serialized objects without duplicating the shards.
        torch.load(tmp.name, map_location="cpu", weights_only=True, mmap=True)
        os.replace(tmp.name, path)
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise


def _copy(target, source):
    shard = _local(target)
    if source.shape != shard.shape or source.dtype != shard.dtype:
        raise ValueError("Incompatible local shard shape or dtype")
    shard.copy_(source)


@torch.no_grad()
def load_rank(recipe, path: Path, step: int):
    params, optimizer, identity = _identity(recipe, step)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or unsafe rank checkpoint")
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if (saved["identity"] != identity or saved["cursor"]["step"] != step + 1
            or saved["weights"].keys() != params.keys()):
        raise ValueError("Wrong rank, step, mesh or optimizer parameter order")
    opt = saved["optimizer"]
    if not opt["state"] or sorted(opt["state"]) != saved["initialized"]:
        raise ValueError("Incomplete AdamW state")
    groups = optimizer.state_dict()["param_groups"]
    if [g["params"] for g in groups] != [g["params"] for g in opt["param_groups"]]:
        raise ValueError("Optimizer parameter IDs changed")
    by_id = {i: params[name] for g, names in zip(groups, identity["order"], strict=True)
             for i, name in zip(g["params"], names, strict=True)}
    for index, state in opt["state"].items():
        param = by_id[index]
        if set(state) != {"step", "exp_avg", "exp_avg_sq"} or state["step"].ndim:
            raise ValueError("Invalid Flash AdamW state")
        for field in ("exp_avg", "exp_avg_sq"):
            # Match the live DTensor mesh and placements without a full all-gather.
            moment = torch.empty_like(param)
            _copy(moment, state[field])
            state[field] = moment
    for name, param in params.items():
        _copy(param, saved["weights"][name])
    optimizer.load_state_dict(opt)
    for scheduler, state in zip(recipe.lr_scheduler, saved["schedulers"], strict=True):
        scheduler.load_state_dict(state)
    recipe.dataloader.load_state_dict(saved["train"])
    recipe.val_dataloader.load_state_dict(saved["validation"])
    recipe.step_scheduler.load_state_dict(saved["cursor"])
    recipe.rng.load_state_dict(saved["rng"])
