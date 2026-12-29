"""Read Hyperflare weight slices through safetensors under Docker's default seccomp policy."""

from contextlib import ExitStack

import torch
from safetensors import safe_open


class _Sources(dict):
    """Keep views for one shard while the Kimi loader prepares a layer."""

    def __init__(self, manifest, names):
        self.manifest = manifest
        self.names = names
        self.shard = None
        self.file = None
        self.stack = ExitStack()

    def __missing__(self, name):
        if name not in self.names:
            raise KeyError(name)
        shard = self.manifest.tensors[name].shard
        if shard != self.shard:
            self.clear()
            self.stack.close()
            self.file = self.stack.enter_context(
                safe_open(self.manifest.snapshot / shard, framework="pt", device="cpu")
            )
            self.shard = shard
        self[name] = self.file.get_tensor(name)
        return self[name]


class _Copies:
    def __init__(self, device):
        self.device = device

    def __call__(self, destination, source):
        if (destination.device != self.device or source.device.type != "cpu"
                or destination.shape != source.shape):
            raise ValueError("Expected a matching checkpoint slice and local CUDA destination")
        # Materialize only this rank's columns before transferring strided views.
        destination.copy_(source.contiguous())
        return True

    def flush(self):
        # copy_ above completes each host-to-device transfer synchronously.
        pass


class MappedWeights:
    """Use Hyperflare's projection and expert packers with synchronous mapped reads."""

    def __enter__(self):
        if self._session is not None:
            raise RuntimeError("Kimi weight loader already open")
        device = torch.device(self.device)
        if device.type != "cuda":
            raise ValueError("Kimi weights require CUDA storage")
        self.device = device if device.index is not None else torch.device("cuda", torch.cuda.current_device())
        self._sources = _Sources(self.manifest, self._selected_names())
        self._session = _Copies(self.device)
        return self

    def __exit__(self, *exc):
        sources, self._sources = self._sources, {}
        self._session = None
        sources.clear()
        sources.stack.close()
