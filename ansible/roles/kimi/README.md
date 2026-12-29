# Kimi K3.1 Pro for occasional reviews

Run from `ansible/` without `--limit`. Kimi is separate from `deploy.yml`. The optional `hermes-kimi.yml` playbook adds the model to the Hermes picker.

## One review

Save the original task, source snippets, test results and DeepSeek's proposed answer in a local text file. Include the actual evidence Kimi should inspect. It has no tools or access to your working tree.

```sh
./run kimi-hyperflare.yml --check -e kimi_action=review -e kimi_input=/absolute/path/question.md
./run kimi-hyperflare.yml -e kimi_action=review -e kimi_input=/absolute/path/question.md
```

The first command checks both hosts, available disk, GPU ownership, host RAM and the local input. The second prepares the model if needed, pauses DeepSeek, runs a 16-rank NCCL test, starts Kimi and requires an authenticated correct answer. It requests maximum reasoning effort with up to 8,192 output tokens including reasoning. Only a complete final answer is saved, at `/absolute/path/question.md.kimi.md` with mode 0600. Existing results are preserved. Reserve 8,192 tokens for the response. The default 131,072-token window leaves 122,880 for the input, instructions and chat formatting. The 262,144 and 524,288 windows leave 253,952 and 516,096 respectively.

A review that started Kimi stops it again. A review using an already running Kimi session leaves it running. Direct DeepSeek and RAG generation are unavailable during the switch and until DeepSeek reloads. The CPU retrieval service is left alone.

## Stage the model

Run `./run kimi-hyperflare.yml` to prepare without taking the GPUs. This builds a local image from the pinned vLLM base, verifies the upstream source archives and downloads the [Moonshot MXFP4 checkpoint](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/c51ef0766d2cef8b78c972f97710245f9866c939). Each host stores a complete 96-shard snapshot (1,454.1 GiB) under `/srv/kimi/<revision>`. Preparation checks free space, resumes partial downloads and verifies the files against the pinned manifest. A source change selects a new local image tag. Check mode renders the launch commands and checks capacity without downloading or starting anything.

With `kimi-hyperflare.yml`, use the defaults for `kimi_weights=mxfp4` and `kimi_offload_gib=0`. The play rejects a different checkpoint or a nonzero offload budget. It never falls back to CPU weights. If either stage runs out of memory, inspect the logs for the last allocated layer and free VRAM. A shorter `kimi_context_length` can help with cache memory only. The play accepts 4,096–524,288 tokens. The installed Hermes Agent needs at least 64,000 tokens.

## Keep the API available for several checks

```sh
./run kimi-hyperflare.yml -e kimi_action=start
ssh -N -L 127.0.0.1:18082:127.0.0.1:8001 blackwells1
```

Use `http://127.0.0.1:18082/v1` with model ID `moonshotai/Kimi-K3.1-Pro` and the existing DeepSeek API credential. Close the SSH tunnel when finished and run `./run kimi-hyperflare.yml -e kimi_action=stop`. Closing the tunnel alone leaves the session running.

Each host runs a systemd unit with a four-hour limit from launch, including loading. Set `-e kimi_session_hours=8` to extend that limit before starting. Stop first to change settings. The units have no boot target. A normal stop, launch failure or expiry releases the shared training lock and restarts only a previously running DeepSeek service. If interrupted, use `stop` on both hosts to recover a partial session, including a Kimi lock left by a hard reboot. Inspect `sudo journalctl -u kimi-review -n 80` on each host.

## Use Kimi from Hermes

For an interactive session without an expiry, use the following commands. The Hermes playbook manages port 18082, so close any manual forward on that port first.

```sh
./run kimi-hyperflare.yml -e kimi_action=start -e kimi_session_hours=0
./run hermes-kimi.yml -e '{"hermes_kimi_profiles":["default","marine-robotics"]}'
```

Select `kimi` and `moonshotai/Kimi-K3.1-Pro` in a new chat. This adds a text and tool provider without switching the profile's default. For a different context, pass the same `-e kimi_context_length=262144` or `-e kimi_context_length=524288` to both plays and any later review. Before changing the limit, wait for active requests to finish and stop the existing session. To review a file on the running session, include the same `-e kimi_session_hours=0` with `kimi_action=review`. A one-shot review starting a new session requires a finite timeout.

The login tunnel can stay in place across sessions. Run `./run kimi-hyperflare.yml -e kimi_action=stop` to release the GPUs. If DeepSeek was already disabled before starting Kimi, it remains disabled. To return that host to Flash, use `ssh blackwells1 sudo systemctl enable --now deepseek-inference.service` after stopping Kimi.

## What runs on each host

The [published TP16 core](https://huggingface.co/local-inference-lab/kimi-k3.1-pro-dspark-flare) needs one 16-GPU host. The [native multi-host launcher](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/multi-host.md) supports one rank per host. This port combines [Hyperflare’s Kimi loader and expert kernels](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/blob/2bbdfb347d726d26f37083049ef38ed71ca7cbae/hyperflare_recipes/recipes/kimi3/weights.py) with vLLM’s attention layers, two-stage pipeline and authenticated API. It runs from the original weights without exporting a Helios core. It supports one text request at a time and omits vision and speculative decoding.

| Host | Decoder layers | Responsibilities |
|---|---|---|
| `blackwells1` | 0–46 | API, embeddings, dense layer, 46 routed layers |
| `blackwells0` | 47–92 | 46 routed layers, final normalization and vocabulary head |

Each stage shards its experts, router, shared MLP and latent projections across eight GPUs. Hyperflare packs MXFP4 expert weights with losslessly compressed scales (CSF) and BF16 activations. Safetensors files are memory mapped only during loading. GPU kernels reuse a shared scale buffer. The stage boundary carries hidden states and attention residuals. Shared-memory NCCL and TCP transport can stage activations in host memory. Direct PCIe peer access stays disabled on these hosts. Keep distributed ports 29487, 29488 and ephemeral ports on the trusted private network. The API binds to loopback.

The full checkpoint used 87.51 GiB per GPU on the head and 87.22 GiB per GPU on the worker during model loading. Runtime workspaces and cache require additional VRAM. FlashKDA exhausted memory during prefill in a full-size rehearsal, so this profile selects Triton for KDA prefill and reserves a fixed GPU cache per rank. The cache reservation per GPU depends on the context and the number of GPUs sharing it. Startup runs the 16-rank collective test and a synthetic CUDA comparison of expert output against independently dequantized weights before requiring an authenticated answer. The authenticated check requires the complete model to compute 17 × 19 correctly.

### Context and GPU memory

| Combined token limit | Sparse cache layout | Cache per GPU |
|---|---|---|
| 4,096–32,768 | Replicated | 512 MiB |
| 32,769–65,536 | Replicated | 1 GiB |
| 65,537–131,072 | Replicated | 1.5 GiB |
| 131,073–262,144 | DCP4 | 768 MiB |
| 262,145–524,288 | DCP4 | 1.5 GiB |

Through 131,072 tokens the service uses the original replicated attention cache. Above that limit, four-way decode context parallelism (DCP) divides each sparse attention layer’s FP8 cache and indexer keys among groups of four GPUs within each TP8 stage. KDA state stays local. No weights or KV blocks move to CPU storage.

The pinned SM120 backend normally returns only the local attention result. The [adapter](files/hyperflare/sm120_dcp.py) uses vLLM’s global top-2,048 selection and local slot mapping, then requests the natural-log softmax normalizer from FlashInfer. A GPU with no selected keys contributes zero output and a log normalizer of negative infinity. vLLM uses those normalizers to combine the partial results. The one-request limit also lets the indexer reserve one context of temporary storage instead of sixteen at 512K, saving 990 MiB per GPU.

### Full-window results on the two Blackwell hosts

Each row below is one authenticated completion with a repeating sequence of token IDs and one generated token. The server reported the full requested count and rejected a separate prompt one token longer than its limit. Times exclude deployment and model loading. Rate is prompt tokens divided by wall-clock seconds.

| Limit | Input + output | Seconds | Input tokens/s | Minimum free MiB on blackwells1 | Minimum free MiB on blackwells0 |
|---|---|---|---|---|---|
| 262,144 | 262,143 + 1 | 1,469.46 | 178.4 | 3,763 | 4,039 |
| 524,288 | 524,287 + 1 | 2,998.87 | 174.8 | 267 | 563 |

Free memory is the lowest `nvidia-smi` sample across eight GPUs per host every ten seconds during each request. The observed difference includes CUDA workspaces and allocator reservations. Only 768 MiB of the difference comes directly from the configured cache budget. The original 131,072-token deployment completed 131,071 + 1 in 663 seconds.

Both configurations returned the exact passphrase from the beginning of a 4,924-token prompt. After each full-window run the model correctly computed a 90-minute passage for 12 nautical miles at 8 knots. The full-window tests establish capacity. They do not establish retrieval or reasoning quality across the entire window.

### Reproduce the component tests

Run `python -m unittest discover -s roles/kimi/tests` from the Ansible directory with the controller dependencies. Install PyTorch, NumPy and safetensors in the test environment to include the CPU tests for shard ownership, routing and the sum of eight partial outputs.

For a CUDA test without the weights, use the built image on an idle eight-GPU host with the same NCCL environment as the service. Mount [tp_smoke.py](tests/tp_smoke.py), [dcp_smoke.py](tests/dcp_smoke.py) and the [pinned model configuration](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/config.json) under `/test` and set a writable `HOME` shared by the eight processes. Inside the container, run the following commands.

```sh
python3 /opt/hyperflare/install.py check
python3 /opt/hyperflare/probe.py
VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=67108864 python3 /test/dcp_smoke.py
torchrun --standalone --nproc-per-node=8 /test/tp_smoke.py
```

The first numerical test compares two 32-expert partitions against a separate FP32 calculation. The attention test compares four cache partitions with the original SM120 kernel and an FP32 reference for one and 64 query tokens, including empty partitions. The final test runs an entire MoE layer with 64 synthetic experts at the original projection widths and checks that every rank returns the same tensor.

## Optional offload profile

The separate `./run kimi.yml` playbook retains vLLM's selective UVA offload. It defaults to a 32,768-token context and [NVIDIA NVFP4](https://huggingface.co/nvidia/Kimi-K3.1-Pro-NVFP4/tree/3af0462972c9cc07e5ba6e0867b44f961ce95e9b) with CUTLASS (1,494.9 GiB per host). Use `-e kimi_weights=mxfp4` with that playbook to reuse Moonshot weights with Marlin. Stop a running session before changing backends. Check free space before preparing another format. Neither playbook evicts a checkpoint.
