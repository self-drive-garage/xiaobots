# Training DeepSeek and Qwen on the same examples

One set of examples teaches two models:

| | DeepSeek V4.1 Flash | Qwen4-35B-A3B |
|---|---|---|
| Use | With a connection, served by `blackwells1` | Without one, for example on the boat |
| What learns | Rank-16 adapters on `wo_a`, the first half of each layer's attention output | Rank-32 adapters on every attention projection in all 40 layers |
| GPUs | 8 | 1 |
| Result | `merged/`, a whole checkpoint, about 306 GB | `adapter/`, about 130 MB |

The released weights never change. A trained result is only a candidate: nothing uses it until you say so.

## Start a run

From the `ansible` folder:

```sh
./run sft.yml -e sft_model=qwen -e sft_data=/absolute/folder -e sft_run=gear-fixes-1
```

`sft_model` is `deepseek` or `qwen`, and every run needs a new name. The other settings and their defaults are in [defaults/main.yml](defaults/main.yml).

1. **While the endpoint keeps serving**, the play checks the examples, the model files and the disk space, runs the trainer's own tests in the serving image, and turns the examples into tokens. For DeepSeek it also compares every prompt and a few losses with the live endpoint. The first Qwen run downloads the model here (114 GB). If anything is wrong, the play stops and removes the new run folder.
2. **With the endpoint off**, it trains, saves the candidate, loads it again and scores it on the test examples.
3. **The endpoint starts again**, whether or not the training worked.

The node does steps 2 and 3 by itself, so they go on if your computer disconnects. To watch a run or to cancel it:

```sh
ssh blackwells1 'sudo tail -f /srv/deepseek/training/gear-fixes-1/train.log'
ssh blackwells1 'sudo systemctl stop sft'
```

The endpoint also returns after a cancelled run. Only a restart of the node in the middle of a run leaves the folder `/etc/deepseek/training.lock` behind, which keeps the endpoint off. Remove it with `sudo rmdir /etc/deepseek/training.lock`, then run `sudo systemctl start deepseek-inference`.

## Examples

The data folder holds `train.jsonl`, `validation.jsonl` and `test.jsonl`, with one example per line. [examples/](examples) has eight synthetic incident examples. A knowledge example supplies all four metadata fields below. A legacy incident example supplies only `incident` as metadata. Both formats share the same split groups, so related examples must stay together even when their formats differ.

| Key | Meaning |
|---|---|
| `concept` | The reusable idea a knowledge example teaches. |
| `task_type` | One of `concept`, `derivation`, `worked_example`, `implementation` or `design`. |
| `split_group` | The shared identity for dependent knowledge examples. |
| `sources` | A nonempty list of objects with `source` and `locator` strings. |
| `incident` | Legacy event identifier replacing the four knowledge fields. |
| `messages` | OpenAI chat messages, including tool calls and their results. Every assistant message is learned unless it has `"learn": false`; the last one always is. |
| `reasoning_content` | Optional reasoning of an assistant message. Give it to all learned messages of an example or to none. |
| `tools` | The function definitions available in this example, if any. |
| `notes` | Optional, never shown to a model. The eventual diagnosis belongs here and not in the prompt. |

The validation examples choose the best epoch. The test examples are used only at the end, to compare the candidate with the untouched model.

The [schema validator](files/data.py) runs locally. It checks message ordering, repeated groups or prompts across splits, source metadata and common secret patterns.

```sh
python3 roles/sft/files/data.py /absolute/folder
```

### Pinned benchmark release

The [release helper](files/release.py) checks the combined SHA-256 of the three split files before and after loading. It also requires one plain user question and assistant answer per row. The private inputs stay outside the checkout. From the `ansible` folder, use the following command to check the pinned release and print counts and hashes only.

```sh
python3 -B roles/sft/files/release.py /absolute/folder
```

`load_verified(folder)` gives the local benchmark all three splits with metadata. Supplying a second directory argument writes two new message-only JSONL files for training and validation. Use an existing private directory. Test answers and source metadata stay out of that export. The general trainer above accepts the broader schema through `data.py`.

An example may have up to 16,384 tokens in either model's format. Longer ones are refused and never cut.

## Use the result

`/srv/deepseek/training/<run>` holds the examples, `train.log`, the candidate and `report.json` with all settings, a hash of the examples, and the test loss before and after. If no epoch beats the untouched model on the validation examples, there is no candidate.

A lower loss means that the model predicts these answers better. Whether it debugs better takes a comparison on [unseen tasks](../../../docs/robotics-development-assistant.md#how-to-know-whether-it-is-working).

**DeepSeek.** Serve the candidate with the first command, and return to the released model with the second:

```sh
./run inference.yml -e deepseek_serving_model_dir=/srv/deepseek/training/gear-fixes-1/merged
./run inference.yml
```

**Qwen.** Copy the adapter, convert it with llama.cpp's own script, and load it next to a 4-bit copy of the model, for example `UD-Q4_K_M` from [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (35 GB in two files). `qwen-config` is a folder with the `config.json` of the released model. These steps come from llama.cpp's source at commit 22cfa6a and have not been tried yet.

```sh
ssh blackwells1 'sudo tar -C /srv/deepseek/training/gear-fixes-1 -cf - adapter' | tar -xf -
python convert_lora_to_gguf.py --base qwen-config adapter --outfile gear-fixes-1.gguf
llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --lora gear-fixes-1.gguf
```

## Why it works this way

- **DeepSeek trains in the arithmetic it is served in.** Its FP8 and FP4 weights unpack exactly to BF16, and activations are rounded at the same places as in DeepSeek's reference code.
- **DeepSeek only learns in `wo_a`.** The server keeps that projection in BF16. It would round the others to FP8 again, which erases small updates. SGLang cannot load adapters for this model, so the candidate is a whole checkpoint. Files without `wo_a` are links to the released ones.
- **Qwen trains from the unrounded release.** The adapter also fits the FP8 and 4-bit copies.
- **Nothing moves directly between GPUs.** These nodes translate addresses (IOMMU), and [NVIDIA warns](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html) that direct copies can then damage data without an error. Everything goes through host memory.

## What has been checked

| Check, on random miniature checkpoints | Result |
|---|---|
| DeepSeek against [an independent implementation](https://github.com/huggingface/transformers/pull/48721), FP64, all rounding steps on | Every token's loss within 2e-15 |
| Qwen against the official Transformers code, FP64 | Every token's loss within 5e-15, gradients within 5e-14 |
| The gradient of every adapter against finite differences | Within 0.01 % |
| Saved candidates loaded again | The same losses as in training |

`tests/` repeats these checks, with the reference values stored, and also covers the examples, the training loop, the comparison with the endpoint and the handover of the GPUs. It needs PyTorch, safetensors and Transformers but no GPU:

```sh
python3 -B -m unittest discover -s roles/sft/tests
```

**Not checked yet:** a run on the real GPUs with the real weights. Speed is unknown. By calculation, the longest examples need 72 GB per GPU for DeepSeek and 93 GB for Qwen, and each GPU has 103 GB. If Qwen runs out of memory, add `-e sft_gpus=2`.

The trainer handles text only, and a run that stopped cannot be continued.
