# DeepSeek through Hermes on macOS

Run `./run hermes.yml` from the Ansible directory as the logged-in Apple Silicon Mac user. The controller creates its own Python environment. The Mac needs a login session and noninteractive SSH access to the inventory host for `blackwells1`, with its host key already trusted. The remote user needs passwordless sudo to read the DeepSeek API key. A fresh build may prompt for Apple's Command Line Tools.

The role installs the [pinned Hermes CLI](https://github.com/samehmohamed88/hermes-agent/tree/0e0384eb060088f2219a9bf55a20fb9cd4564fe7), its isolated Python and Node runtimes, and Desktop under `~/Applications/Hermes.app`. A matching CLI and verified Desktop are reused, even if the build cache was removed. The role refuses to replace an unrelated app, an unrecognized checkout or a running app that needs replacement.

Two per-user SSH LaunchAgents connect loopback ports to `blackwells1`. The role accepts a preexisting alias if it resolves to the configured account and host. New tunnels use the inventory user and host directly.

| Hermes provider | Local API | Remote port | Model |
|---|---|---|---|
| `custom:blackwells1` | `http://127.0.0.1:18081/v1` | 8000 | `deepseek-ai/DeepSeek-V4.1-Flash-1214` |
| `custom:rivah` | `http://127.0.0.1:18083/v1` | 18083 | `deepseek-rag` |

The main and auxiliary routes use the direct model. Select `deepseek-rag` for document retrieval. Both routes depend on the inference server and pause during distributed training.

The role verifies both model IDs with authenticated `/v1/models` requests before changing the profile. The credential stays in the private `~/.hermes/.env` file under `XIAOBOTS_DEEPSEEK_API_KEY`. The YAML merger updates the two managed providers, model settings, auxiliary routes and fallback settings while preserving other providers, comments, skills, sessions and memories. Start a new session to pick up the routes. The role leaves running sessions alone.

Use `./run hermes.yml -e hermes_client_stage_only=true` to provision the CLI, Desktop and login tunnels before the services are ready. Run the full play afterward to authenticate and activate the routes.

## Add the Kimi reviewer

After [starting Kimi](../kimi/README.md), run `./run hermes-kimi.yml` to add `custom:kimi` to the existing default profile. To include a named profile, list the profiles explicitly.

```sh
./run hermes-kimi.yml -e '{"hermes_kimi_profiles":["default","marine-robotics"]}'
```

This adds a separate login tunnel from `127.0.0.1:18082` to `blackwells1:8001` over SSH. It checks the authenticated model ID and context limit before merging the Kimi provider and its high reasoning setting. Pass the same `-e kimi_context_length=...` or `-e kimi_api_port=...` used at launch if you changed either. Each selected profile reuses the private DeepSeek credential. DeepSeek can be offline.

Start a new chat in a selected profile and choose **kimi** → **moonshotai/Kimi-K3.1-Pro**. The current default model and auxiliary routes stay unchanged. The model accepts text and tool calls. Stopping Kimi leaves its picker entry and login tunnel available for the next run.

## Verification

```sh
./run hermes.yml --syntax-check
./run hermes-kimi.yml --syntax-check
.venv/bin/python -B -m unittest discover -s roles/hermes_client/tests -v
./run hermes.yml --check
```

Check mode inspects installed software and validates the settings. It skips tunnel changes, endpoint checks and profile activation. Unit tests use temporary checkouts, sample configurations and simulated macOS services.
