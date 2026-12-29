# xiaobots

| Folder | Contents |
| --- | --- |
| [`platform/powerray`](platform/powerray/README.md) | The app for the PowerRay: drive, record, let a policy steer, simulate and replay. |
| [`robotics/runtime`](robotics/runtime) | Runs a DAG of components, live or on a virtual clock. It knows nothing about a particular robot. |
| [`robotics/system`](robotics/system) | Programs, connections and files, for the components. |
| [`training/agent/sft`](training/agent/sft/README.md) | Dataset validation, release export and token checks for supervised fine-tuning. |
| [`training/agent/benchmark`](training/agent/benchmark/README.md) | Offline checks, evaluation and scoring for the robotics assistant. |
| [`tools`](tools) | Helpers for working in this repository. |
| [`ansible`](ansible/README.md) | Mistral Flash and Hermes deployment and two-node training orchestration. |

What belongs to one robot goes into `platform/<robot>`. What every robot can use goes into `robotics`, which
never depends on `platform`.

## Build and test

Install [Bazelisk](https://github.com/bazelbuild/bazelisk) (`brew install bazelisk`). It gets the Bazel version
in `.bazelversion`, and Bazel gets the compiler and the libraries.

```sh
bazel test //...
bazel run //platform/powerray -- simulation
bazel run //tools:format
```
