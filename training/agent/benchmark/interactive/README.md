# Interactive marine debugging benchmark

The [runner](../debugging.py) measures whether a model can reproduce a defect, repair a Python module and verify the change across tool calls. It reports results separately from the [multimodal benchmark](../MULTIMODAL.md). It never trains a model, starts a server or selects a checkpoint.

The eight [public examples](examples.py) exercise the whole workflow. They include a sonar conversion error, a survey split that leaks frames between folds and a bilge pump that switches off too soon. Both test suites and the fixes are public. Use private cases for evaluation.

## Run a comparison

Use a POSIX controller with Python 3.9 or newer, a local Linux Docker engine and a trusted, credential-free grading image with Python 3.12 at `/opt/venv/bin/python3` and NumPy installed. For example, build a local image with the following Dockerfile. Record its full image ID and reuse that image for all participants.

```dockerfile
FROM python:3.12-slim
RUN python -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir numpy==2.2.6
```

From the repository root, name an unused private directory outside the checkout. The first label must be `base`. Give each participant a distinct immutable served model ID. Repeat `--model` for additional checkpoints. If your Docker installation requires noninteractive sudo, include `--sudo` on both preparation and collection commands.

```sh
runner=training/agent/benchmark/debugging.py
run="$HOME/robotics-benchmarks/runs/debug-trial"
image=$(docker image inspect --format '{{.Id}}' marine-grader)
python3 -B "$runner" prepare --run "$run" --examples --image "$image" \
  --model base "$BASE_ID" --model tuned "$TUNED_ID"
```

Preparation pins the code, case hashes, tool schemas, model IDs, generation limits and image. It checks that each faulty module fails and each reference passes both suites. No model is needed for these 32 checks.

Supply an authenticated OpenAI-compatible chat endpoint on loopback with streaming token usage, automatic tool calling, a 32,768-token context and low reasoning effort. Serve the specified model before each collection. The API key comes from standard input or `--key-fd`. The runner checks the catalog and stream model ID and probes a tool round trip before sending case data.

```sh
python3 -B "$runner" collect --run "$run" --label base --port "$BASE_PORT" < "$BASE_KEY_FILE"
python3 -B "$runner" collect --run "$run" --label tuned --port "$TUNED_PORT" < "$TUNED_KEY_FILE"
python3 -B "$runner" report --run "$run"
```

Run one collection at a time. Repeat the same command to resume after an infrastructure error. The runner saves each model response before invoking tools and each tool result before the next turn. A request interrupted before its response commits may be repeated. Completed failures count as outcomes. Reports require every planned participant and verify saved transcript and score receipts. Keep the entire run directory private, including `report.json`, `report.md` and the session files.

## Private suite

Replace `--examples` with `--suite "$CASES_JSON" --sha256 "$TRUSTED_DIGEST"`. Keep that file outside the checkout and unchanged for the entire evaluation. Use a trusted JSON array with the same structure as `examples.cases()`. Supply two independent cases per domain, covering world models, learning, perception and estimation, and control and evaluation.

Each case has a unique lowercase `id`, a `domain`, a `task`, a `files` mapping, two Python test scripts named `public` and `hidden`, and a corrected module named `reference`. The model can read `interface.md`, `incident.csv`, `solution.py` and the public checks. It can replace only `solution.py`. Keep the reference and hidden assertions out of model-visible fields. The runner cannot detect all forms of answer leakage.

The scripts import `solution` and call pure functions. Arguments and return values cross a JSON boundary by value. Use finite numbers and lists. Do not rely on in-place changes or exception identity. The checker and the candidate run in separate, non-root containers with no network, GPU or host directory mounts. They have a shared 12-second deadline and limits of one CPU and 256 MiB each. Containers share the host kernel. Use a dedicated, isolated evaluator for untrusted code.

## Scoring and limits

- A **functional repair** changes the source and passes both the public and hidden checks.
- A **verified repair** also requires reading the source and reproducing the original failure before the first edit, passing a public retest after the final edit and submitting a nonempty answer. The explanation is ungraded.
- Each model has ten tool rounds, 18 operations, 14,500 bytes of tool feedback, 8,192 generated tokens including the final answer, at most 3,072 generated tokens per turn and 20 minutes of active interaction. Temperature is zero and top-p is one.
- The four domains receive equal weight. Comparisons pair the same cases and enumerate all 256 ordered within-domain bootstrap samples for 95% intervals. Two cases per domain give very limited statistical precision. Intervals can collapse and do not adjust for multiple comparisons.

Run `python3 -B -m unittest discover -s training/agent/benchmark` for offline tests. Set `MARINE_SANDBOX_IMAGE` to the full local image ID to include Docker tests, `MARINE_SANDBOX_SUDO=1` if required, and `FLASH_TEKKEN` to a compatible local tokenizer file for optional native tokenization checks.
