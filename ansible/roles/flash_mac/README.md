# Local Mistral 5 Flash for Hermes on Apple silicon

From the Ansible directory, run the following as the logged-in Mac user with
Apple Command Line Tools installed. The play runs entirely on localhost.

```sh
./run flash-mac.yml
hermes -p mistral-flash-local
```

In Hermes Desktop choose **Local** and **mistral-flash-local**, then start a
new chat. The play leaves your current connection, profile and chats alone.
It uses the same [Hermes installer and revision](../../group_vars/all.yml)
as the remote playbook.

## Model and capacity

[DwarfStar](https://github.com/antirez/ds4) runs the 422B Mistral 5 Flash
Preview on Metal. The [GGUF](https://huggingface.co/antirez/mistral-5-flash-gguf)
uses Q8_0 dense weights and TQ2/TQ2_5 routed experts. It is a quantization
of the base model. Local output can differ from the Blackwell deployment.
The training adapters stay on the training hosts.

Allow 133.75 GiB for the file plus 10 GiB free space. The play checks the
source and model SHA-256 digests, resumes interrupted weight transfers, and
keeps a receipt to avoid hashing unchanged weights again. The source, weights
and `server.log` live in `~/.local/share/xiaobots/flash-mac/`.

The 48 GiB configuration streams experts from the SSD. It requests 640
cache slots and one 65,536-token context. DwarfStar starts with a 4,096-token
prefill batch and reduces it if allocation fails. Each batch reuses expert
weights across tokens. Keeping at least 512 slots lets one layer fit.
The pinned Hermes client requires at least 64,000 tokens.
Other memory-heavy apps compete with the cache. Long prompts can take a
while to process. The server has a single slot and queues concurrent requests.

## Local profile

The play checks that the LaunchAgent owns the loopback listener, verifies
the loaded model and context, and tests generation before publishing the
profile. Rerunning it leaves a matching running job alone. It refuses a
different job, a conflicting profile, or a manually edited configuration.

Like the [remote profiles](../hermes_remote/templates/config.yaml.j2),
the Mac uses `custom:mistral-flash`, Chat Completions, text and tools,
low reasoning and automatic compaction at 80% without advance summarization.
The Mac uses DwarfStar's model ID `mistral-5-flash` and the local context
limit. It keeps manual approvals for commands on the Mac and starts in
the parent of the checkout (override with `-e flash_mac_workspace=/path`).
There is no router, gateway registration or remote fallback. Any local
process can access the unauthenticated API on `http://127.0.0.1:18085/v1`.

## Service controls

The play starts the user LaunchAgent for this login. To conserve memory,
the agent stays stopped after a logout or reboot until you start it again.
After logging in, rerun the playbook or use the start command below.
Stop it only when your local chats are idle.

```sh
job="gui/$(id -u)/com.xiaobots.mistral-flash"
launchctl print "$job"         # status
launchctl kill SIGTERM "$job"  # stop
launchctl kickstart "$job"     # start
```

To change the port, context, or cache, first stop the idle job with
`launchctl bootout "$job"` and move
`~/Library/LaunchAgents/com.xiaobots.mistral-flash.plist` aside. Rerun
the play with the desired [defaults](defaults/main.yml). Keep the same
overrides on subsequent runs.
