# GLM-5.4 on two Blackwell nodes

From the Mac's `ansible` directory, run these plays in order with Docker/CDI
on both hosts and the persistent Hermes gateway installed on blackwells1.

```sh
./run glm54.yml
./run hermes-glm54.yml
```

The first play controls one distributed model. Run it with both hosts available
and Hermes idle. The second play checks the authenticated model and then routes
the installed remote `default` and `marine-robotics` profiles, including auxiliary
calls. It keeps the Desktop connection, profile selection, local model, workspace
and chat histories. An existing chat may pin its earlier model or reasoning
effort. Use a new chat to pick up the new profile defaults. The regular
`hermes-remote.yml` selects Mistral.

## Weights and runtime

* Both hosts use [Z.ai's block-FP8 release](https://huggingface.co/zai-org/GLM-5.4-FP8/tree/71be587564e3239426c8e2aa674a4aae3b70006b)
  directly with Triton. The model ID is `GLM-5.4-FP8`. The context limit is
  524,288 tokens including generation, with one active request and FP8 KV.
* On blackwells1 the complete checkpoint occupies 705 GiB. The worker on
  blackwells0 needs about 285 GiB for 57 original shards covering layers
  26–53 and both loop gates. Allow 32 GiB of free space after download and
  room for the Docker image. The downloader resumes partial files and verifies
  the source index, Git blob hashes and LFS SHA-256 hashes. A worker-only index
  lists the locally available tensors. The original files remain intact.
* The first four GPUs on blackwells1 run the first 26 layers. All eight GPUs on
  blackwells0 run the middle 28 layers twice. The last four GPUs on blackwells1
  run the final 24 layers. Each stage keeps its tensor-parallel collectives local.
* The image pins the amd64 SGLang GLM-5.4 release with the SM120
  [sparse attention changes](https://github.com/JustinTong0323/sglang/pull/52).
  FlashInfer must read GLM's inline KV scales as arbitrary FP32. The launcher
  uses eager execution, single-stream indexing, PyTorch top-k and broadcasts
  the chosen indices within each stage to mitigate
  [reported divergence past 2,048 tokens](https://github.com/JustinTong0323/sglang/pull/52#issuecomment-8209099869).
  Check long-prompt generation and tool calls after runtime changes.

## Operation

Stage only the weights with `./run glm54.yml --tags snapshot`. This is the
only mode that supports a single host via `--limit`. Run the full play without
a limit to install both launchers. A changed unit, key, checkpoint or inactive
peer causes both processes to restart together. The service refuses to evict
other GPU users. After readiness the play enables GLM and disables any legacy
Mistral replicas at boot.

The hosts need a trusted network with the configured interface, TCP rendezvous
port 29490 on blackwells1 and peer connectivity for Gloo and NCCL sockets.
Rerun the play if the head node's interface address changes. The authenticated
API stays on `http://127.0.0.1:8001/v1` on blackwells1. The worker exposes
only local health checks on port 8001. Each service reads its own private
credential under `/etc/glm54`. Only the head's credential is used by Hermes.

Inspect `systemctl status glm54.service` and `journalctl -u glm54.service` on
both hosts. To free the GPUs permanently, stop and disable `glm54.service` on
both hosts. To recover a disconnected pipeline, run the full play again.
