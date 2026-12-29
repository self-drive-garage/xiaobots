# Remote Hermes with Mistral 5 Flash

Run `./run hermes-remote.yml` from the Ansible directory after Mistral is serving on
`blackwells1`. Both hosts use the revision and installer SHA-256 in
[`group_vars/all.yml`](../../group_vars/all.yml). On a Mac without a Hermes
home, launcher or app, Ansible builds the CLI and Desktop from the fork.
For an existing installation, first upgrade the CLI, Desktop and gateway to
the same pin. The playbook refuses to replace a checkout at a different revision.

| Component | Location |
|---|---|
| Agent and tools | `/srv/hermes/hermes-agent` |
| Default and marine-robotics profiles | `/srv/hermes/state` and `/srv/hermes/state/profiles/marine-robotics` |
| Gateway and new chat working directory | `/srv/hermes/workspace/xiaobots` |
| Git checkout | `/srv/hermes/workspace/xiaobots/repo` |
| Project Python environment | `/srv/hermes/workspace/xiaobots/.venv` |
| Model API | `127.0.0.1:8000/v1` on the server |
| Persistent gateway | `hermes-remote.service` on `127.0.0.1:9120` |
| Desktop connection | **blackwells1 (persistent)** via SSH on `127.0.0.1:19120` |
| Web shortcut | [marine-robotics](http://127.0.0.1:19120/?profile=marine-robotics) in `~/Applications/Hermes Web.webloc` |

Both remote profiles use the same Mistral 5 Flash model, a 1,048,576-token context
and low reasoning. [The shared profile template](templates/config.yaml.j2)
sets `compression.threshold` to `0.80`, so automatic compaction normally starts
at 838,860 tokens. With `compression.prepare_ahead` set to `false`, Hermes
waits for the summary when compaction is due.
The native provider setting `session_affinity_header`
sends the conversation ID as `X-Hermes-Affinity` to the loopback router for
[per-session routing](../../README.md#serving-and-hermes).
Their provider tables and model overrides are replaced,
including previous fallback routes. The model credential comes from
`/etc/mistral/api-key`. Desktop receives a separate gateway token. The playbook
checks model identity, context, and gateway authentication before registering
the connection as Desktop's primary at launch.

[`hermes_remote_profile`](defaults/main.yml) selects `marine-robotics` for new
Desktop chats and the browser shortcut. Desktop reads the saved route on
launch. The web app remembers its own preference per browser, so use the
shortcut to select the remote profile explicitly. It contains no token.
The system service starts as `default` and serves both profiles.
Pass `-e hermes_remote_activate=false` to register the connection while leaving
the current launch settings and shortcut alone.

On first install the role copies the Git checkout, including history and
uncommitted files, into a staging directory. It excludes common credentials,
caches and build outputs listed in `files/workspace.exclude`. The outer workspace
and its datasets stay on the controller. An existing checkout is left intact.
Use `git -C repo status` from the workspace to inspect the checkout.

New chats in both remote profiles use `approvals.mode: "off"`. Hermes skips
its normal terminal approval prompts. Changing the mode in Desktop updates the
selected profile for future chats too. The workspace separates ordinary output
from source files, but the agent still has write access to `repo/`.

On older installs, finish active work and stop `hermes-remote.service` before
applying the role. It moves the original `xiaobots/` checkout to `repo/` with
its local changes and leaves a relative `xiaobots -> repo` link for saved
paths. It refuses conflicting checkouts, unexpected links, foreign origins
and live gateway moves. New installs have no legacy link. Existing chats
retain their saved working directory until moved in Hermes.

The gateway runs under the remote login account and survives Desktop disconnects.
Configuration changes restart it, so finish pending agent work before applying.
Chat databases stay on their original machines. During distributed SFT the
gateway remains available, but agent calls require inference to be running.
