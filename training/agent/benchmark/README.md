# Robotics assistant benchmarks

The harness compares first attempts on held-out knowledge questions and isolated source reviews. It uses the same [release verifier](../sft/release.py) and [schema loader](../sft/data.py) as the SFT data checks. The repository contains the evaluation code and synthetic tests. The actual evaluation requires private inputs.

The [interactive debugging benchmark](interactive/README.md) evaluates repairs across multiple tool calls. Models can inspect incident evidence, edit a module, run public tests and revise the fix. A separate checker verifies regressions.

## Compare deployed Flash models

After the [two-host deployment](../../../ansible/roles/sft/README.md#compare-with-the-original),
run `python3 -B training/agent/benchmark/compare.py 'Your prompt'` from the checkout,
or pipe a prompt on stdin. The command uses the trusted blackwells0 and blackwells1
SSH aliases. It checks the two model identities before printing final answers.

For a scored trial, set `XIAOBOTS_FLASH_RUN` to the training run name throughout
collection, import and grading. This selects only `flash` on blackwells0 and
`flash-sft` on blackwells1, each on its own loopback router at port 8000. Follow
the [operations guide](ops/README.md) with a fresh trial and fetch both hosts.
Use one evaluator for both sets of code checks. Unset the variable for the
original four-model benchmark.

## Offline checks

From the repository root, run the following tests with Python 3.9 or newer. They use the standard library and synthetic fixtures. They need no model, private dataset, network or GPU.

```sh
python3 -B -m unittest discover -s training/agent/benchmark
python3 -B -m unittest discover -s training/agent/sft/tests
```

## Private workspace

Keep both data directories outside the Git checkout and exclude them from training and retrieval except for the intended training and validation messages. [paths.py](paths.py) resolves the following defaults relative to the checkout, independent of the current working directory.

| Directory beside the checkout | Override | Contents |
| --- | --- | --- |
| `sft-data/` | `XIAOBOTS_SFT_DATA` | The three pinned JSONL splits and the local audit |
| `robotics-benchmarks/` | `XIAOBOTS_BENCHMARK_DATA` | Private questions, contracts, rubrics, checkers, review fixtures, runs and reports |

On the controller, run `python3 -B training/agent/benchmark/prepare.py --check` to verify the approved release, historical prefixes, existing prompt export, group index and knowledge rubrics without writing. The check uses `audit/checks.json` from the dataset and `runs/release.json` from the private benchmark. Keep the frozen predecessor in `.private/robotics-releases/bbc681007708/sft-data/` beside the current dataset. The check authenticates the archive, the first 56 test prompts, groups and categories, and the original 16 contracts.

To rebuild the two exports, run `python3 -B training/agent/benchmark/prepare.py` with the approved private `knowledge/contracts.json` in place. Only `knowledge/questions.json` and each case's `engineering/ID/input/` tree go to the serving host. Keep `knowledge/index.json`, reference answers, grade keys and rubrics with the evaluator. Never commit run data, credentials or generated HTML. The [operations guide](ops/README.md) covers collection, isolated executable checks and retrieval.

## Evaluation protocol

- **Knowledge** covers 167 questions across 68 held-out groups. Each gets one tools-off response of up to 8,192 generated tokens. Sixteen of the 49 implementation questions append a fixed API contract and require executable checks. Review the other 33 against their rubrics. The historical 56-question, 52-group subset is also reported separately. The sensitivity table breaks out three tasks related to earlier training examples and reports the other 164 independently.
- **Engineering** uses ten independent sessions with read-only access to one in-memory case each. Report eight transfer reviews, a regression and its paired control separately. Transfer cases overlap knowledge topics. Avoid pooling them as additional independent groups.
- **Calibration** uses three validation prompts and one separate engineering case. They never contribute to scores.
- **Budgets** use temperature zero, top-p one, low reasoning effort, a two-hour deadline and a 65,536-token context. During a review the client allows six tool rounds, 18 operations, 40,000 UTF-8 bytes of excerpts and 4,096 exploration tokens. After exploration the final response gets up to 8,192 tokens. An earlier answer ends the case. Report the 150-word review limit separately.

## Grading

Use a fresh run name for each trial. Resume only that same trial. The default name is `full`. The frozen historical run is read-only. Run these commands from the checkout after collecting the responses and executable results.

```sh
python3 -B training/agent/benchmark/grade.py blind --run trial
python3 -B training/agent/benchmark/remaining.py --run trial
```

Give reviewers only the anonymized packets in `runs/trial/review/`. Keep `key.json`, model directories and timings separate. Each `grades-*.json` file maps anonymous IDs to a five-character binary string and a short explanation, for example `{"example-id": ["11110", "Missing the last criterion"]}`. Passing requires four of five points, every mandatory criterion and a passing executable result where applicable. Incomplete answers count as misses. Resolve infrastructure errors and executable reviews before publishing a score. Use the [recovery procedure](ops/README.md) for service failures. Changing a prompt requires a new trial.

```sh
python3 -B training/agent/benchmark/grade.py summarize --run trial
python3 -B training/agent/benchmark/report.py --run trial
```

Use `interim` in place of `summarize` to include only fully collected models while others are pending. Final scoring requires all configured models. The private run directory receives `scores.csv`, `summary.json`, `score-snapshot.json` and `results.html`. The report reads its private snapshot so later changes to answers or grading criteria cannot alter it. The HTML embeds questions, answers and scoring criteria. The group percentage averages pass rates within groups, giving each group equal weight. Timings include queueing and generation. Throughput depends on the tokenizer, serving engine and concurrency.
