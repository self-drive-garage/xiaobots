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
dataset and exports outside Git.

## Examples

[The format validator](data.py) checks split groups, metadata, chat order
and common secret patterns. The pinned dataset has one plain user question
and one assistant answer per line. Knowledge rows record `concept`, `task_type`,
`split_group` and a nonempty `sources` list with source and locator strings.
The shared validator also handles legacy incidents. The Flash exporter keeps
only the two messages in each training and validation row.

| Split | Rows | Groups | Use |
|---|---:|---:|---|
| Training | 992 | 322 | One pass, 62 updates of 16 examples |
| Validation | 166 | 65 | Validation loss over 30,393 supervised tokens after the pass |
| Test | 167 | 68 | Held out on the controller |

The native Tekken processor renders a low-effort empty thinking block and
supervises the assistant suffix through the end token. The [CPU check](check_tokens.py) verifies
the exact answer, the prompt mask and the shifted next-token labels.
Inputs use 1,024 positions after shifting. Overlong examples fail the check.
Ten extra validation slots have no supervised labels so all 16 ranks participate
without weighting any examples twice.
