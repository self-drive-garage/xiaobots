# Benchmark operations

Run these commands from `training/agent/benchmark/`. Keep hostnames, key files, SSH aliases, prompts, checkers, rubrics, model files and outputs outside the repository. The [path settings](../paths.py) accept `XIAOBOTS_BENCHMARK_DATA` and `XIAOBOTS_SFT_DATA`. The defaults are `robotics-benchmarks/` and `sft-data/` beside the checkout.

## Collect answers

Use an approved machine with the expected loopback model already running. Set `XIAOBOTS_BENCHMARK_HOST` to its short hostname in a private shell profile. Set `XIAOBOTS_BENCHMARK_KEY_FILE` to an absolute, private, single-line key file, or pipe the key to [execute.sh](execute.sh) on stdin. The serving process needs only the private `knowledge/questions.json` export and `engineering/*/input/` trees. Keep the answer keys and SFT splits on the controller.

```sh
bash ops/execute.sh flash pilot --run trial
bash ops/execute.sh flash all --run trial
python3 -B ops/status.py --model flash --run trial --ready
```

Check the four pilot outcomes before running the scored suites. Use the same fresh run name across models and tools. The default is `full`. The [status command](status.py) counts resolved attempts by suite, including model misses. With `--ready` it exits nonzero for missing records or unresolved errors. It makes no network requests.

Ordinary resumption skips all existing records. After two infrastructure errors the client stops scheduling tasks and interrupts active requests. Interrupted attempts are recorded as `error`. After verifying the failure, retry the affected records explicitly. For example, use `bash ops/execute.sh flash knowledge --run trial --retry-errors --ids 02` for knowledge task 02. The client checks the model, prompt and any engineering fixture, then preserves the error in `prior_errors`. Timeouts, truncations and other model misses stand. Resolve every service error before scoring.

To retrieve responses and code results, set `XIAOBOTS_BENCHMARK_SSH` to a trusted SSH alias on the controller. Optionally set `XIAOBOTS_BENCHMARK_REMOTE_DATA` to the remote data directory. It defaults to `robotics-benchmarks` relative to the remote home directory. Run `bash ops/fetch.sh trial` with rsync installed and the host key already verified.

Fetch stages downloads privately and checks the whole batch for conflicts before installing files. It accepts a changed attempt only if a retry preserves the original infrastructure error and uses the same inputs. It checks candidate code results against the downloaded or existing responses. Use a fresh trial if prompts change. Leave historical runs and legacy summaries frozen.

## Check code

The private evaluator needs a local Docker daemon, the exact [Python image](verify_code.py) already cached, and `knowledge/check.py` plus `knowledge/contracts.json` in its private data directory. Keep the checker in an owner-only directory and ensure the bind-mounted file is readable by container UID 65534. Set `XIAOBOTS_BENCHMARK_HOST` to the approved evaluator's short hostname. Run [reference.py](reference.py) on the controller and pipe its output directly to the isolated evaluator through a trusted channel. For a shared controller and evaluator, use the following commands.

```sh
python3 -B ops/reference.py | python3 -B ops/verify_code.py reference --run trial
python3 -B ops/verify_code.py flash --run trial
```

Use the same code revision, checker and contracts on both machines. Keep a local copy of the pinned SFT release on the controller. The grader verifies the reference answers against that release and checks the run, checker, contracts, image, model and response fingerprints. Require a passing reference calibration before grading model code. If the calibration changes, repeat every candidate check against it.

Each contract task gets a fresh, offline, non-root container with resource limits and a read-only checker. Keep candidate programs off the host interpreter. A candidate that exceeds its CPU or in-container time limit fails that case. The evaluator limits stdout and stderr to 8 KiB each. Unexpected exits, excessive output, bad checker responses and host timeouts require review. The evaluator saves the other results and exits nonzero for unresolved cases.

Inspect each `review` in the private results. Fix infrastructure problems and rerun the evaluator on the **same saved answers**. If inspection confirms that the candidate supplied invalid syntax, ambiguous code blocks or a missing interface, record that decision with `python3 -B ops/verify_code.py flash --run trial --confirm-failure 02`, substituting the affected IDs. This preserves the original checker review and executes no code. Infrastructure failures cannot be confirmed as candidate misses.

Fetch the resolved results again before using the [grader](../grade.py) for rubric review. Blinding fixes the submission, rubric and executable result for each graded answer. Scoring saves `score-snapshot.json` for report rendering. Keep this file private because it contains prompts, answers and grades.

## Optional manual model launch

For Flash or Qwen, [stage.py](stage.py) uses `huggingface_hub` to fetch missing public files into the private `models/` directory. Verify licenses, capacity and the approved host first. Use `--check-only` for offline file verification. [serve.sh](serve.sh) checks every pinned blob, then runs one foreground container with the key file and checkpoint mounted read-only. Qwen executes checkpoint Python. Review those files before serving. Confirm the chosen GPUs and loopback port are free, set `GPU_IDS` explicitly and pin a locally available `XIAOBOTS_VLLM_IMAGE` by repository digest. Docker access and the NVIDIA container runtime are required.

```sh
python3 -B ops/stage.py flash
bash ops/serve.sh flash
```

Use four or eight GPUs for Flash, one or two for Qwen. Qwen accepts replica indices 0–3 via `REPLICA`. The launcher leaves existing services alone. Wait for server readiness before collection.
