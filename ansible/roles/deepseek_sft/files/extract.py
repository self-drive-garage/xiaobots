"""Generate teacher-forced, post-normalization features on one eight-GPU replica."""
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from dataset import rows, validate


def examples(path, node, limit, encode):
    for i, messages in enumerate(rows(path)):
        if i % 2 != node:
            continue
        prompt = encode(messages[:-1])
        complete = encode(messages)
        if not prompt or complete[:len(prompt)] != prompt or len(complete) <= len(prompt):
            raise ValueError(f"Row {i+1} has an ambiguous assistant boundary")
        if len(complete) > limit:
            raise ValueError(f"Row {i+1} exceeds the {limit} token limit")
        # State at prompt[-1] predicts the first answer token. Include EOS in loss.
        yield complete[:-1], complete[len(prompt):]


def extract_row(engine, ids, targets, head):
    result = engine.generate(
        input_ids=ids, sampling_params={"temperature": 0, "max_new_tokens": 1},
        return_hidden_states=True,
    )
    states = torch.tensor(result["meta_info"]["hidden_states"][0], dtype=torch.bfloat16)
    if states.shape != (len(ids), head.shape[1]) or not torch.isfinite(states).all():
        raise ValueError("Expected the full normalized prefill sequence")
    # Check the extractor's final vector against a real greedy prediction.
    scores = torch.mv(head, states[-1]).float()
    if scores.max() - scores[result["output_ids"][0]] > 0.5:
        raise ValueError("Captured hidden state did not reproduce the frozen head prediction")
    return {"x": states[-len(targets):].clone(), "y": torch.tensor(targets)}


def main():
    import sglang
    from transformers import AutoTokenizer

    model = Path(os.environ["BASE_MODEL"])
    work = Path("/work")
    params = json.loads((work / "params.json").read_text())
    path = work / "data.jsonl"
    if validate(path) != params["dataset_sha256"]:
        raise ValueError("Dataset changed after validation")

    sys.path.insert(0, str(model / "encoding"))
    from encoding import encode_messages, tokenize_prompt
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)

    def encode(messages):
        return tokenize_prompt(encode_messages(messages, thinking_mode="chat"), tokenizer)

    settings = (path, int(os.environ["NODE_RANK"]), params["max_tokens"], encode)
    count = sum(len(y) for _, y in examples(*settings))
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    head = load_file(model / index["head.weight"])["head.weight"]
    required = count * (head.shape[1] * head.element_size() + 8) + 4 * 1024**3
    if shutil.disk_usage(work).free < required:
        raise ValueError("Insufficient scratch space for projected features and merged head")

    engine = sglang.Engine(
        model_path=str(model), tp_size=8, ep_size=8, max_running_requests=1,
        context_length=max(4096, params["max_tokens"]), chunked_prefill_size=-1,
        mem_fraction_static=0.88, disable_custom_all_reduce=True,
        enforce_disable_flashinfer_allreduce_fusion=True,
        kv_cache_dtype="fp8_e4m3", fp8_gemm_runner_backend="flashinfer_cutlass",
        moe_runner_backend="flashinfer_mxfp4",
        engram_config={"placement": "gpu", "replication": "none", "lookup": "all_reduce"},
        disable_radix_cache=True, disable_decode_cuda_graph=True,
        disable_prefill_cuda_graph=True, return_hidden_states_mode="full",
        enable_decoder_swa_bounded_replay=False,
    )
    try:
        for i, (ids, targets) in enumerate(examples(*settings)):
            save_file(extract_row(engine, ids, targets, head), work / f"{i}.safetensors")
        print(f"Extracted {count} assistant tokens", flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
