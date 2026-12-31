# Mistral 5 Flash on the Blackwells and Apple silicon

Run commands here on the Mac. `./run` sets up the pinned Ansible controller.
The normal deployment touches `blackwells1` and the Mac. A named
[training run](roles/sft/README.md) and the optional comparison deploy use both hosts.

```sh
./run deploy.yml
```

The inventory expects trusted SSH host keys, key login and passwordless sudo on
Ubuntu 24.04 x86-64 with eight 96 GB RTX PRO 6000 Blackwell cards per server.
The platform role provisions the driver, Docker and the container runtime if
missing. Docker must discover the eight GPU devices through
[NVIDIA CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html).
The working server uses Docker 29.1.3 and NVIDIA Container Toolkit 1.20.3.
A required driver reboot is opt-in with `-e mistral_allow_reboot=true`.
Use an active Mac login. Ansible can install the pinned Hermes CLI and Desktop
on a fresh Mac. It checks the revision of an existing installation before proceeding.

| Command | Scope |
|---|---|
| [`./run glm54.yml`](roles/glm54/README.md) | Serve GLM-5.4-FP8 at 524,288 tokens on all 16 GPUs across both Blackwell hosts. |
| [`./run hermes-glm54.yml`](roles/glm54/README.md) | Connect both installed remote Hermes profiles and Hermes Desktop to GLM-5.4. |
| [`./run flash-mac.yml`](roles/flash_mac/README.md) | Run Flash locally on an Apple silicon Mac and create the isolated `mistral-flash-local` profile. |
| `./run inference.yml --tags prepare` | Install host prerequisites and verify or resume the pinned checkpoint. |
| `./run inference.yml` | Start both replicas and the session router. The startup guard refuses occupied GPUs and port conflicts. |
| `./run inference.yml --tags verify_router` | Check session assignments with authenticated model catalog requests. |
| `./run hermes-remote.yml` | Set up the Mac client, remote gateway, profiles and SSH tunnel. Desktop and the web shortcut open `marine-robotics`. |
| `./run credentials.yml --vault-id iris@prompt` | Install the six vaulted tool logins under the remote Hermes account. |
| `./run comparison.yml -e sft_run=flash-001` | Deploy a verified completed run on blackwells1 and the original on blackwells0. |
| `./run sft.yml` | Check `../../sft-data` locally. No host or GPU work. |

## Serving and Hermes

The model is [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29).
The 13 native weight shards and supporting files occupy 240.6 GiB in
`/srv/mistral/model`. Allow another 80 GiB for working space plus room for images.
The downloader verifies the upstream Git and SHA-256 hashes and checks the shard
index. It retains a file fingerprint receipt and refuses to replace corrupt
published files.

Each vLLM replica uses four GPUs, three speculative tokens, text and tool
calling, and a 1,048,576-token context. They share a read-only checkpoint and the
server-generated key in `/etc/mistral/api-key`. All listeners are loopback-only.

| Service | GPUs | Port |
|---|---|---|
| `mistral-inference@0` (flash-0) | 0–3 | 8001 |
| `mistral-inference@1` (flash-1) | 4–7 | 8002 |
| `mistral-router` (HAProxy) | — | 8000 |

[Hermes](roles/hermes_remote/README.md) runs from the XiaoBots Git checkout on
`blackwells1` and connects to `http://127.0.0.1:8000/v1`. The first request with a
new Hermes conversation ID takes the next healthy replica in round-robin order.
HAProxy [stores a hash of the ID](https://docs.haproxy.org/2.8/configuration.html#4.2-stick%20on)
for repeat requests. Calls without an ID rotate separately. The response header
`X-Mistral-Replica` identifies the serving instance.

If one replica goes down, subsequent calls can use the other. Interrupted streams
are never replayed. A recovered replica rejoins rotation for new sessions.
Assignments expire after seven idle days or a router restart. The router holds up
to 100,000 assignments. Both replicas depend on the same host, router and gateway.

Desktop connects to **blackwells1 (persistent)** through the SSH forward from
port 19120 to 9120 with a separate gateway credential. Open
[the web app](http://127.0.0.1:19120/?profile=marine-robotics) through the same
tunnel. Both remote profiles use automatic context compaction. Start a new remote chat
after switching models. Existing sessions can retain earlier model selections.

The [benchmark harness](../training/agent/benchmark/README.md) uses separate serving ports.
Its Flash client expects port 18101. This deployment uses 8000 for the router
and 8001 and 8002 for Flash replicas. Avoid running the DeepSeek and Kimi
benchmark clients against these occupied ports.

## Private tool access

The credentials play is independent of normal deployment. The controller reads
`../../.private/xiaobots-tools.vault.yml` or an encrypted file specified by
`-e tools_vault=/absolute/path`. Keep the vault file and password outside Git.
Use `--vault-id iris@/absolute/private/password-file` for noninteractive access.
The SSH account on `blackwells1` owns the mode 0600 netrc file. Hermes and tools
executed as that account can read it. No credentials go into the model image,
repository or dataset.

Keep `xiaobots-tools-services.yml` next to the vault, or pass its path as
`-e tools_services=/absolute/path`. Its `services` list contains six entries
of the form `[host.example.org, login, vault_netrc_example_token]`.
The third field names a password in the vault. A login can reference a
vault variable such as `"{{ tools.vault_netrc_gerrit_username }}"`.
Keep this mapping private with mode 0600.
It preserves entries outside its managed block. AWS and PDX are unconfigured.

## Verification

```sh
for play in deploy.yml inference.yml hermes-remote.yml credentials.yml sft.yml flash-mac.yml; do
    ./run "$play" --syntax-check || exit 1
done
for role in mistral_model hermes_client hermes_remote sft flash_mac; do
    .venv/bin/python -B -m unittest discover -s "roles/$role/tests" || exit 1
done
ssh blackwells1 'systemctl is-active mistral-inference@0 mistral-inference@1 mistral-router hermes-remote'
ssh blackwells1 'sudo journalctl -u "mistral-inference@*.service" -n 30 --no-pager'
```

The Blackwell deployment checks readiness, model identity, context and authentication without
generating a completion. Reapplying an unchanged service leaves it running.
