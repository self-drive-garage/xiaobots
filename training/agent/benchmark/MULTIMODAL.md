# Multimodal benchmark

Use [vision.py](vision.py) with the [multimodal reader](../sft/MULTIMODAL.md).
Run the following offline checks from the repository root with an external release directory,
its trusted manifest digest and an empty output directory outside the checkout.

```sh
V=training/agent/benchmark/vision.py
python3 -B "$V" check --dataset "$DATASET" --sha256 "$PIN"
python3 -B "$V" dry-run --dataset "$DATASET" --sha256 "$PIN" --runs "$OUTPUT"
```

The first command verifies the inputs and constructs requests locally. The second uses simulated
answers to test scoring and reporting. The report compares original images, omitted images and
replacement images. Replacement selects a different group's ordered pair when possible and falls
back to individual pictures. A row without enough substitutes has no shuffled result.

The CLI also supports collection, blind review, optional judging and scoring. See each subcommand's
`--help` for its arguments. CSV records show the basis of a score. An automatic match alone can miss
a contradictory statement. The HTML report embeds input images and answers, so keep outputs protected.

Code execution is disabled by default. The optional `--run-code` flag executes Python with the
caller's permissions. Only enable it on reviewed inputs in an isolated environment.

## Not proven on this machine

Offline tests do not establish live serving compatibility or model performance. The optional
benchmark launcher accepts `XIAOBOTS_BENCHMARK_VISION=1` for Flash. Text mode remains the default.
