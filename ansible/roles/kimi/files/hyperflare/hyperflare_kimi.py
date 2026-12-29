"""Hyperflare Kimi K3.1 MoE shards for vLLM's two-stage text decoder."""
import logging
from collections import defaultdict

import torch
from torch import nn
from torch.nn.functional import linear

LOG = logging.getLogger("vllm.hyperflare")
STAGES = ((0, 47), (47, 93))
TP = 8
LAYER = "language_model.model.layers."
EMBED = "language_model.model.embed_tokens.weight"
TAIL = {
    "language_model.lm_head.weight", "language_model.model.norm.weight",
    "language_model.model.output_attn_res_proj.weight",
    "language_model.model.output_attn_res_norm.weight",
}


def decoder_tensors(manifest, stage):
    """Read only the local, non-MoE text tensors through the stock attention loader."""
    from safetensors import safe_open

    start, end = STAGES[stage]
    files = defaultdict(list)
    for name, info in manifest.tensors.items():
        if name.startswith(LAYER):
            index, _, field = name[len(LAYER):].partition(".")
            if not start <= int(index) < end or field.startswith("block_sparse_moe."):
                continue
        elif not (name == EMBED if stage == 0 else name in TAIL):
            continue
        files[info.shard].append(name)
    for shard, names in files.items():
        with safe_open(manifest.snapshot / shard, framework="pt", device="cpu") as source:
            for name in names:
                yield name, source.get_tensor(name)


def select_experts(logits, correction, top_k):
    # The correction chooses the experts. Only the original probabilities mix them.
    scores = logits.sigmoid()
    ids = (scores + correction).topk(top_k, dim=-1).indices
    weights = scores.gather(-1, ids)
    return ids.int(), weights / weights.sum(dim=-1, keepdim=True)


def check_decoder(model, loaded, device):
    # vLLM skips its missing-parameter check for quantized checkpoints.
    for name, parameter in model.named_parameters():
        if name not in loaded:
            raise RuntimeError(f"Missing Kimi decoder weight {name}")
        if parameter.device != device:
            raise RuntimeError(f"Expected {name} on {device}, got {parameter.device}")


class HyperflareMoE(nn.Module):
    """Local projections and experts use the same shard boundaries as KimiWeightLoader."""

    def __init__(self, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.weights = None

    def bind(self, weights, runtime, group, pointwise, begin, config):
        if self.weights is not None:
            raise RuntimeError("Restart the service to change Hyperflare weights")
        self.weights = weights
        self.runtime = runtime
        self.group = group
        self.ops = pointwise
        self.begin = begin
        self.top_k = config["num_experts_per_token"]
        self.eps = config["rms_norm_eps"]

    def forward(self, x):
        w = self.weights
        down = linear(x, w["latent_down_rows"])
        # BF16 inputs with FP32 router output, as in the Kimi recipe.
        logits = torch.mm(x, w["router"].T, out_dtype=torch.float32)
        latent = self.group.all_gather(down, dim=-1)
        logits = self.group.all_gather(logits, dim=-1)
        ids, probabilities = select_experts(logits, w["correction"], self.top_k)
        partial = self.runtime(w["experts"], latent, ids, probabilities)
        # Normalize the complete sum before slicing this rank's up-projection columns.
        total = self.group.all_reduce(partial)
        local = x.new_empty((len(x), w["latent_norm"].numel()))
        self.ops.rms_norm_columns(total, w["latent_norm"], local, self.eps, begin=self.begin)
        routed = linear(local, w["latent_up"])
        shared = w["shared"]
        gate_up = linear(x, shared["gate_up"])
        intermediate = x.new_empty((len(x), shared["down"].shape[1]))
        self.ops.situ(gate_up, intermediate)
        return self.group.all_reduce(routed + linear(intermediate, shared["down"]))


def load_stage(model, decoder_loader):
    """Load exactly 46 local routed layers, compressing their scales one at a time."""
    from experts import RoutedExperts
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.kimi3 import pointwise
    from hyperflare_recipes.recipes.kimi3.weights import KimiWeightLoader
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from mapped import MappedWeights
    from vllm.distributed import get_pp_group, get_tp_group
    from vllm.model_executor.offloader.base import NoopOffloader, get_offloader

    class MoELoader(MappedWeights, KimiWeightLoader):
        def load_attention(self, index):
            # The KDA and DSA kernels use vLLM's own projection layouts.
            return None

    tp, pp = get_tp_group(), get_pp_group()
    decoder = model.language_model.model
    if tp.world_size != TP or pp.world_size != len(STAGES):
        raise ValueError("Hyperflare Kimi requires PP2 x TP8")
    stage = pp.rank_in_group
    start, end = STAGES[stage]
    if (decoder.start_layer, decoder.end_layer) != (start, end) or decoder.use_sequence_parallel:
        raise ValueError("Expected Kimi pipeline partition 47,46 without sequence parallelism")
    if not isinstance(get_offloader(), NoopOffloader):
        raise TypeError("Hyperflare requires device-resident weights")

    manifest = inspect_indexed_checkpoint(model.model_config.model)
    loaded = decoder_loader.load_weights(decoder_tensors(manifest, stage), mapper=model.hf_to_vllm_mapper)
    device = torch.device("cuda", torch.cuda.current_device())
    check_decoder(model, loaded, device)
    runtime = RoutedExperts(device)
    shard = TensorParallelShard(tp.rank_in_group, TP)
    layers = range(max(1, start), end)
    prefixes = tuple(f"{LAYER}{i}." for i in layers)
    # The direct loader uses CPU metadata and explicitly places every weight
    # on the selected GPU. Its prepared tensors require normal version counters.
    with torch.inference_mode(False), torch.no_grad(), torch.device("cpu"), MoELoader(
        manifest, device, shard=shard, prefixes=prefixes, expert_scale_compression="csf"
    ) as loader:
        cfg = loader.config.text
        if (loader.config.dsa is None or cfg["num_hidden_layers"] != 93
                or cfg["first_k_dense_replace"] != 1 or cfg["num_experts"] != 896
                or cfg["routed_scaling_factor"] != 1 or cfg["num_experts_per_token"] != 16):
            raise ValueError("Expected the Moonshot Kimi K3.1 Pro text checkpoint")
        first, _ = shard.partition(cfg["routed_expert_hidden_size"])
        begin = torch.tensor([first], dtype=torch.int32, device=device)
        for index in layers:
            block = decoder.layers[index].block_sparse_moe
            if not isinstance(block, HyperflareMoE) or block.layer_idx != index:
                raise RuntimeError(f"Unpatched Kimi layer {index}")
            raw = loader.load_layer(index)
            weights = {key: raw[key] for key in (
                "latent_down_rows", "latent_up", "latent_norm", "router", "correction", "shared", "experts"
            )}
            experts = weights["experts"]
            if experts.plan.scale_compression != "csf" or experts.device != device:
                raise RuntimeError(f"Missing GPU CSF experts at layer {index}")
            projections = [value for key, value in weights.items() if key not in ("shared", "experts")]
            projections.extend([weights["shared"]["gate_up"], weights["shared"]["down"]])
            if any(t.device != device for t in projections):
                raise RuntimeError(f"Expected layer {index} projections on {device}")
            block.bind(weights, runtime, tp, pointwise, begin, cfg)
            if shard.rank == 0 and (index - layers.start + 1) % 10 == 0:
                LOG.info("Hyperflare stage %d loaded through layer %d, %.2f GiB free",
                         stage, index, torch.cuda.mem_get_info(device)[0] / 2**30)
    torch.cuda.synchronize(device)
    LOG.info("Hyperflare stage %d TP rank %d loaded %d routed layers on %s, %.2f GiB free",
             stage, shard.rank, len(layers), device, torch.cuda.mem_get_info(device)[0] / 2**30)
    return loaded
