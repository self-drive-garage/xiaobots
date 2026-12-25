# DeepSeek on the two Blackwell hosts

From this directory on an Apple Silicon Mac, run the following as the logged-in user.

```sh
./run deploy.yml
```

The wrapper bootstraps an isolated Python 3.13 controller and pinned Ansible dependencies. The inventory assumes two Ubuntu 24.04 x86-64 machines, eight RTX PRO 6000 Blackwell Server Edition GPUs each, working DNS, a trusted SSH host key, authorized key login and passwordless sudo for the inventory account. The two hosts need routing to one another on the selected training interface, including the rendezvous ports 29487 and 29611 and ephemeral ports. No public inference listener is needed. Use an active macOS login session for the SSH LaunchAgents. A fresh native build may require Apple's Command Line Tools.

The platform role provisions Python and system packages, the NVIDIA driver and toolkit when needed, Docker, an unprivileged service account and a digest-pinned SGLang image. A required driver reboot is opt-in with `-e deepseek_allow_reboot=true`. The deployment leaves BIOS, IOMMU, disk formatting and unrelated workloads alone.

## Layout

| Component | Location | Purpose |
|---|---|---|
| Base checkpoint | Both nodes, `/srv/deepseek/model` | [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) with original weights |
| Inference | `blackwells1`, loopback port 8000 | One SGLang instance with TP8 and EP8 and a 131,072-token context |
| Retrieval | `blackwells1`, loopback port 18083 | CPU SQLite FTS5 retrieval and a streaming OpenAI chat endpoint |
| SFT | Both nodes, eight ranks each | Text-only low-rank adaptation of the frozen model's output projection |
| Hermes | Mac | CLI and Desktop, with direct and retrieval providers over SSH |

Each node needs about 475.3 GiB for the pinned files plus the container image and at least 60 GiB spare for caches and training. The verifier resumes partial downloads, checks the Git or LFS hash of each published file and validates all 48 shards against the index. Reapplying uses the local verification receipt while metadata is unchanged. Repeated deployments do not retrain or stop a healthy endpoint when inputs are identical.

## Operations

| Command | Behavior |
|---|---|
| `./run deploy.yml` | Provision both hosts and the Mac. Checks all 16 ranks on initial deployment. |
| `./run platform.yml` | Provision the host dependencies and the runtime image. |
| `./run model.yml` | Resume or verify the checkpoint on both hosts. |
| `./run preflight.yml` | Test all 16 GPUs while idle. Fails if GPUs are in use. |
| `./run inference.yml` | Apply the serving unit, verify authentication and require a correct generated answer. |
| `./run rag.yml` | Refresh the index and verify the retrieval service. |
| `./run hermes.yml` | Install or adopt the pinned native apps, verify tunnels and update the default profile. |
| `./run sft.yml` | Install training files. Supply both training arguments below to launch. |

Use `./run` without limiting the host set for deployment, distributed preflight and training. The single-host playbooks already select the intended host. The SSH tunnels forward `127.0.0.1:18081/v1` to the direct API and `127.0.0.1:18083/v1` to RAG. Both require the generated credential. It stays in `/etc/deepseek/api-key` on the serving host and the private Hermes environment on the Mac. The roles preserve sessions, skills and unrelated providers. Start a new Hermes session after changing the profile. See [Hermes](roles/hermes_client/README.md) and [RAG](roles/deepseek_rag/README.md).

## Training

```sh
./run sft.yml -e deepseek_sft_dataset=/absolute/path/messages.jsonl -e deepseek_sft_run_id=example-001
```

The controller validates the data and run identity before pausing inference. During training, chat and RAG generation are unavailable. Preflight reduces a scalar and a 16 MiB tensor and gathers the ranks. Both hosts use shared memory locally and TCP sockets between hosts. Direct GPU peer transfers and custom all-reduce are disabled for the observed translated IOMMU configuration. A fresh eight-rank local test runs on every inference start.

The SFT play restores the previously active engine after the run. Completed IDs with matching parameters skip training. Interrupted output directories are preserved for diagnosis. If the controller is killed, check both hosts for running jobs before clearing any stale `/etc/deepseek/training.lock` on the serving host. Review [training details and limitations](roles/deepseek_sft/README.md) before using a new corpus.

A trained candidate stays separate. To serve a verified candidate, set `deepseek_serving_model_dir` in `group_vars/all.yml` to `/srv/deepseek/training/<run>/merged` and reapply `./run inference.yml`. Restore the default to return to the unmodified checkpoint.

## Diagnostics

```sh
ssh blackwells1 'sudo systemctl status deepseek-inference deepseek-rag --no-pager'
ssh blackwells1 'sudo journalctl -u deepseek-inference -n 80 --no-pager'
./run deploy.yml --syntax-check
for role in deepseek_model deepseek_rag hermes_client; do
    .venv/bin/python -B -m unittest discover -s "roles/$role/tests"
done
```

The diagnostic SSH examples use local aliases. The playbooks themselves use inventory DNS names. Tests for SFT additionally need PyTorch and safetensors.
