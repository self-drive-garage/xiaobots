# Benchmark operations

Run these commands from `training/agent/benchmark/`. Keep hostnames, key files, SSH aliases, prompts, checkers, rubrics, model files and outputs outside the repository. The [path settings](../paths.py) accept `XIAOBOTS_BENCHMARK_DATA` and `XIAOBOTS_SFT_DATA`. The defaults are `robotics-benchmarks/` and `sft-data/` beside the checkout.

## Collect answers

Use an approved machine with the expected loopback model already running. Set `XIAOBOTS_BENCHMARK_HOST` to its short hostname in a private shell profile. Set `XIAOBOTS_BENCHMARK_KEY_FILE` to an absolute, private, single-line key file, or pipe the key to [execute.sh](execute.sh) on stdin. The serving process needs only the private `knowledge/questions.json` export and `engineering/*/input/` trees. Keep the answer keys and SFT splits on the controller.

```sh
bash ops/execute.sh flash pilot --run trial
bash ops/execute.sh flash all --run trial
python3 -B ops/status.py --model flash --run trial --ready
```

Check the four pilot outcomes before running the scored suites. Use the same fresh run name across models and tools. The default is `full`. The [status command](status.py) counts records, including failures, by suite. With `--ready` it exits nonzero for missing records. It makes no network requests.

To retrieve responses and code results, set `XIAOBOTS_BENCHMARK_SSH` to a trusted SSH alias on the controller. Optionally set `XIAOBOTS_BENCHMARK_REMOTE_DATA` to the remote data directory. It defaults to `robotics-benchmarks` relative to the remote home directory. Run `bash ops/fetch.sh trial` with rsync installed and the host key already verified.

## Check code

The private evaluator needs a local Docker daemon, the exact [Python image](verify_code.py) already cached, and `knowledge/check.py` plus `knowledge/contracts.json` in its private data directory. Keep the checker in an owner-only directory and ensure the bind-mounted file is readable by container UID 65534. Set `XIAOBOTS_BENCHMARK_HOST` to the approved evaluator's short hostname. Run [reference.py](reference.py) on the controller and pipe its output directly to the isolated evaluator through a trusted channel. For a shared controller and evaluator, use the following commands.

```sh
python3 -B ops/reference.py | python3 -B ops/verify_code.py reference --run trial
python3 -B ops/verify_code.py flash --run trial
```

Require a passing reference calibration before grading model code. Each contract task gets a fresh, offline, non-root container with resource limits and a read-only checker. The evaluator stores only results. Keep candidate programs off the host interpreter. Use the [grader](../grade.py) for the rubric review.

## Optional manual model launch

For Flash or Qwen, [stage.py](stage.py) uses `huggingface_hub` to fetch missing public files into the private `models/` directory. Verify licenses, capacity and the approved host first. Use `--check-only` for offline file verification. [serve.sh](serve.sh) checks every pinned blob, then runs one foreground container with the key file and checkpoint mounted read-only. Qwen executes checkpoint Python. Review those files before serving. Confirm the chosen GPUs and loopback port are free, set `GPU_IDS` explicitly and pin a locally available `XIAOBOTS_VLLM_IMAGE` by repository digest. Docker access and the NVIDIA container runtime are required.

```sh
python3 -B ops/stage.py flash
bash ops/serve.sh flash
```

Use four or eight GPUs for Flash, one or two for Qwen. Qwen accepts replica indices 0–3 via `REPLICA`. The launcher leaves existing services alone. Wait for server readiness before collection.
