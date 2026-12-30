# Robotics assistant supervised fine-tuning

The controller validates the private release with [data.py](data.py) and
[release.py](release.py). The [benchmark](../benchmark/README.md) calls
`release.load_verified(folder)` to read the same checked splits. The
[Ansible role](../../../ansible/roles/sft/README.md) stages
[check_tokens.py](check_tokens.py) alongside the
[NeMo recipe](../../../ansible/roles/sft/files/recipe.yaml) on both Blackwell
nodes. The recipe uses the same data loader as the token check.

## Offline checks

From the repository root, run the tests with the [synthetic fixtures](examples/)
and verify the private release if available. Neither command starts training.

```sh
python3 -B -m unittest discover -s training/agent/sft/tests
python3 -B training/agent/sft/release.py ../sft-data
```

The release helper verifies the combined SHA-256 before and after loading.
It prints counts and hashes. An optional second argument names an existing
private directory for new message-only training and validation files.
Test answers and source metadata stay on the controller. Keep the private
dataset and exports outside Git. Review both message text and source scope
before pinning a release. The exporter refuses unapproved platform sources.
The current release replaces private design examples with debugging exercises.

## Examples

[The format validator](data.py) checks split groups, metadata, chat order
and common secret patterns. The pinned dataset has one plain user question
and one assistant answer per line. Knowledge rows record `concept`, `task_type`,
`split_group` and a nonempty `sources` list with source and locator strings.
The shared validator also handles legacy incidents. The Flash exporter keeps
only the two messages in each training and validation row.

Legacy tool arguments must match the supported schema in [data.py](data.py).
Complete traces answer every call. An incident may explicitly use
`tool_call_target: true` to end on a learned request. Replay edits and tests
against the pre-fix source before accepting an incident. The synthetic
heading-controller test demonstrates this check with an in-memory fixture.

| Split | Rows | Groups | Use |
|---|---:|---:|---|
| Training | 992 | 320 | Five passes, 310 updates of 16 examples |
| Validation | 166 | 65 | 31,666 supervised tokens at baseline, every ten updates and at each epoch end |
| Test | 167 | 68 | Held out on the controller |

The native Tekken processor renders a low-effort empty thinking block and
supervises the assistant suffix through the end token. The [CPU check](check_tokens.py)
requires an exact prompt and answer round trip, one end token, correct input
and label alignment, and 205,451 training and 31,666 validation labels.
Inputs use 1,024 positions after shifting. Overlong examples fail the check.
Ten extra validation slots have no supervised labels so all 16 ranks participate
without weighting any examples twice.

The [validation hook](validation_recipe.py) checks the global label count and
finite loss at baseline and every validation pass. After training, the same
image checks 310 training updates and 36 validation records. It reloads the
latest and lowest-loss rank-256 adapters on CPU.
It checks the configured tensor pairs, dimensions, finite values and a nonzero
decoder update. The adapter reload test requires PyTorch and safetensors.
The [restart state](rank_state.py) preserves each worker’s trainable weights,
optimizer, schedulers, loaders and RNG. See the [resume procedure](../../../ansible/roles/sft/README.md#resume-an-interrupted-run).
The [CPU restart test](tests/resume_smoke.py) runs inside the trainer image
with the recipe in the working directory and the SFT Python files on `PYTHONPATH`.
It checks data order and the next updates after a mid-epoch save and an epoch boundary.
Serving compatibility and answer quality require separate evaluation.
