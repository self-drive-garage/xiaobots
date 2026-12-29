"""Bounded-memory MXFP4 expert buckets with persistent Adam state.

FP32 master weights live in host-owned storage. BF16 moments and temporary
gradients live on node-local NVMe. Only one bucket is open during an update.
"""
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_LEVELS = np.array([0.0, .5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_CODES = np.arange(8, dtype=np.uint8)
_SAFE_KEY = re.compile(r"^[A-Za-z0-9_.-]+$")


def temporary(path):
    """Keep suffixes intact so .mom and .json never share a temporary file."""
    return path.with_name(path.name + ".tmp")


def float_to_bf16(values):
    """Round FP32 to bfloat16, stored as its uint16 bit representation."""
    raw = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = raw + np.uint32(0x7FFF) + ((raw >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def bf16_to_float(values):
    raw = np.asarray(values, dtype=np.uint16).astype(np.uint32) << 16
    return raw.view(np.float32)


def pack_mxfp4(values, group_size=32):
    """Pack a 2-D tensor as E2M1 pairs plus one UE8M0 scale per group."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("MXFP4 expects a finite 2-D tensor")
    if group_size < 2 or group_size % 2:
        raise ValueError("MXFP4 group size must be positive and even")
    rows, columns = values.shape
    groups = math.ceil(columns / group_size)
    padded = np.zeros((rows, groups * group_size), dtype=np.float32)
    padded[:, :columns] = values
    blocks = padded.reshape(rows, groups, group_size)

    maximum = np.max(np.abs(blocks), axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        exponents = np.ceil(np.log2(maximum / 6.0)).astype(np.int64)
    exponents = np.where(maximum == 0, 0, exponents)
    exponents = np.clip(exponents, -127, 127)
    scales = (exponents + 127).astype(np.uint8)
    scale = np.exp2(exponents).astype(np.float32)[:, :, None]
    scaled = blocks / scale

    signs = (scaled < 0).astype(np.uint8) * 8
    magnitude = np.abs(scaled)
    distances = np.abs(magnitude[:, :, :, None] - _LEVELS)
    codes = np.argmin(distances, axis=3).astype(np.uint8) + signs
    low = codes[:, :, 0::2]
    high = codes[:, :, 1::2]
    packed = (low | (high << 4)).reshape(rows, groups * (group_size // 2))
    return packed, scales


def unpack_mxfp4(packed, scales, shape):
    """Restore an E2M1/UE8M0 tensor to its requested original shape."""
    rows, columns = shape
    packed = np.asarray(packed, dtype=np.uint8)
    scales = np.asarray(scales, dtype=np.uint8)
    if len(shape) != 2 or packed.ndim != 2 or packed.shape[0] != rows:
        raise ValueError("Invalid packed MXFP4 shape")
    groups = scales.shape[0] if scales.ndim == 1 else scales.shape[1]
    width = packed.shape[1] // groups
    if scales.shape != (rows, groups) or packed.shape != (rows, groups * width):
        raise ValueError("Packed weights and scales disagree")
    codes = np.empty((rows, groups, width * 2), dtype=np.uint8)
    codes[:, :, 0::2] = packed.reshape(rows, groups, width) & 15
    codes[:, :, 1::2] = packed.reshape(rows, groups, width) >> 4
    signs = np.where(codes & 8, -1.0, 1.0).astype(np.float32)
    magnitude = _LEVELS[codes & 7]
    exponents = scales.astype(np.int64) - 127
    scale = np.exp2(exponents).astype(np.float32)[:, :, None]
    restored = signs * magnitude * scale
    return restored.reshape(rows, groups * width * 2)[:, :columns]


@dataclass
class Bucket:
    key: str
    shape: tuple
    master_path: Path
    moments_path: Path
    master: np.ndarray
    moments: np.ndarray


class BucketStore:
    """Persistent FP32 masters and BF16 Adam moments, one open bucket at a time."""

    def __init__(self, nvme_root, host_root):
        self.nvme = Path(nvme_root)
        self.host = Path(host_root)
        self.nvme.mkdir(parents=True, exist_ok=True)
        self.host.mkdir(parents=True, exist_ok=True)
        self.open_cache = {}

    @staticmethod
    def _key(key):
        if not _SAFE_KEY.fullmatch(key):
            raise ValueError(f"Unsafe bucket key: {key!r}")
        return key

    def _paths(self, key):
        self._key(key)
        return self.host / f"{key}.f32", self.nvme / f"{key}.mom"

    def _shape_path(self, key):
        self._key(key)
        return self.nvme / f"{key}.json"

    def create(self, key, native):
        native = np.asarray(native, dtype=np.float32)
        if native.ndim != 2 or not np.isfinite(native).all():
            raise ValueError("A native expert bucket must be a finite 2-D tensor")
        master_path, moments_path = self._paths(key)
        shape_path = self._shape_path(key)
        if master_path.exists() and moments_path.exists() and shape_path.exists():
            return self.open(key)
        if master_path.exists() or moments_path.exists() or shape_path.exists():
            raise ValueError(f"Partial bucket exists: {key}")

        master_tmp = temporary(master_path)
        moments_tmp = temporary(moments_path)
        shape_tmp = temporary(shape_path)
        master = np.memmap(master_tmp, dtype=np.float32, mode="w+", shape=native.shape)
        moments = np.memmap(moments_tmp, dtype=np.uint16, mode="w+", shape=(2, *native.shape))
        master[:] = native
        moments[:] = 0
        master.flush()
        moments.flush()
        del master, moments
        shape_tmp.write_text(json.dumps(list(native.shape)) + "\n")
        master_tmp.rename(master_path)
        moments_tmp.rename(moments_path)
        shape_tmp.rename(shape_path)
        return self.open(key)

    def open(self, key):
        if key in self.open_cache:
            return self.open_cache[key]
        master_path, moments_path = self._paths(key)
        shape_path = self._shape_path(key)
        if not master_path.exists() or not moments_path.exists() or not shape_path.exists():
            raise FileNotFoundError(f"Missing bucket: {key}")
        shape = tuple(json.loads(shape_path.read_text()))
        if len(shape) != 2 or any(size < 1 for size in shape):
            raise ValueError(f"Invalid saved bucket shape: {key}")
        master = np.memmap(master_path, dtype=np.float32, mode="r+", shape=shape)
        moments = np.memmap(moments_path, dtype=np.uint16, mode="r+", shape=(2, *shape))
        if master.shape != moments.shape[1:] or moments.shape[0] != 2:
            raise ValueError(f"Invalid bucket shape: {key}")
        bucket = Bucket(key, master.shape, master_path, moments_path, master, moments)
        self.open_cache[key] = bucket
        return bucket

    def close(self, key):
        bucket = self.open_cache.pop(key, None)
        if bucket is not None:
            bucket.master.flush()
            bucket.moments.flush()

    def update(self, key, grad, lr=.0001, step=1, beta1=.9, beta2=.999, eps=1e-8):
        """Update one bucket and leave it open for immediate MXFP4 publication."""
        if step < 1 or lr <= 0:
            raise ValueError("Adam requires a positive step and learning rate")
        bucket = self.open(key)
        grad = np.asarray(grad, dtype=np.float32)
        if grad.shape != bucket.shape or not np.isfinite(grad).all():
            raise ValueError(f"Invalid gradient for {key}")
        m = bf16_to_float(bucket.moments[0])
        v = bf16_to_float(bucket.moments[1])
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad * grad
        bucket.moments[0] = float_to_bf16(m)
        bucket.moments[1] = float_to_bf16(v)
        m_hat = m / (1 - beta1 ** step)
        v_hat = v / (1 - beta2 ** step)
        bucket.master -= lr * m_hat / (np.sqrt(v_hat) + eps)
        bucket.master.flush()
        bucket.moments.flush()
        return np.array(bucket.master, copy=True)

    def keys(self):
        return sorted(path.stem for path in self.host.glob("*.f32"))


class ExpertStream:
    """Record active experts and update each one independently per step."""

    def __init__(self, store):
        self.store = store
        self.active = {}
        self.step_number = 0

    def record(self, key, native):
        self._key(key)
        bucket = self.store.create(key, native)
        self.store.close(key)
        self.active[key] = bucket.shape

    def submit(self, key, grad):
        self._key(key)
        if key not in self.active:
            self.active[key] = np.asarray(grad).shape
        grad = np.asarray(grad, dtype=np.float32)
        if grad.shape != self.active[key] or not np.isfinite(grad).all():
            raise ValueError(f"Invalid active expert gradient: {key}")
        path = self.nvme_path(key)
        temp = temporary(path)
        grad.tofile(temp)
        temp.rename(path)

    def nvme_path(self, key):
        self._key(key)
        return self.store.nvme / f"{key}.grad"

    @staticmethod
    def _key(key):
        BucketStore._key(key)

    def step(self, publish, lr=.0001):
        if not self.active:
            return {"step": self.step_number, "buckets": 0}
        if set(self.active) - set(self.store.keys()):
            raise ValueError("Active expert has no persistent bucket")

        published = []
        for key in sorted(self.active):
            grad_path = self.nvme_path(key)
            if not grad_path.exists():
                raise FileNotFoundError(f"Missing active expert gradient: {key}")
            grad = np.fromfile(grad_path, dtype=np.float32).reshape(self.active[key])
            master = self.store.update(key, grad, lr=lr, step=self.step_number + 1)
            packed = pack_mxfp4(master)
            # The bucket stays open during publish, so peak open buckets is one.
            publish(key, master, packed)
            self.store.close(key)
            grad_path.unlink()
            published.append(key)

        self.step_number += 1
        self.active = {}
        manifest = {"step": self.step_number, "buckets": self.store.keys()}
        path = self.store.nvme / "manifest.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, sort_keys=True) + "\n")
        temporary.rename(path)
        return {"step": self.step_number, "buckets": len(published)}

    def memory_budget(self, parameters, native_checkpoint_bytes,
                      host_available, nvme_available, engram_bytes=196e9):
        """Two-way sharding; no dequantized duplicate checkpoint is needed."""
        master_per_node = int(parameters * 4 / 2)
        moments_per_node = int(parameters * 4 / 2)  # two BF16 moments = 4 bytes
        host_needed = master_per_node + int(engram_bytes)
        nvme_needed = moments_per_node + int(native_checkpoint_bytes)
        return {
            "fits": host_needed <= host_available and nvme_needed <= nvme_available,
            "needs_bf16_checkpoint": False,
            "master_per_node": master_per_node,
            "moments_per_node": moments_per_node,
            "host_needed": host_needed,
            "nvme_needed": nvme_needed,
        }
