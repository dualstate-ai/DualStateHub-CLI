---
tags: [quickstart, llm, nlp, sentiment]
dataset: [IMDB]
framework: [transformers, dualstate-hub]
---

# Federated Learning with transformers and DualState Hub (Quickstart Example)

This introductory example trains a small transformer classification model with
Flower and loads both the model and the dataset from
[DualState Hub](https://hub.dualstate.eu) through the `dualstate-hub` Python SDK.
No Hugging Face Hub access is used: the SDK downloads the repository snapshots
into the local DualState Hub cache, and `transformers` / `datasets` read the
downloaded local paths with `local_files_only=True`.

The example is adapted from Flower's
[`quickstart-huggingface`](https://github.com/adap/flower/tree/main/examples/quickstart-huggingface)
(`flwr new @flwrlabs/quickstart-huggingface`), renamed to `quickstart-ds-hub`,
with the Hugging Face Hub downloads replaced by the DualState Hub SDK.

In the default configuration, a BERT-tiny style sequence classifier is trained
on an IMDB-style text classification dataset. Change `model-name` and
`dataset-name` in `pyproject.toml` (or with `--run-config`) to point at the
repositories available in your DualState Hub deployment. When `push-to-hub =
true`, the `ServerApp` creates a federated simulation run, logs per-round
metrics, and uploads per-round checkpoints through `CheckpointReporter`.

## Set up the project

### Fetch the app

Install Flower and the DualState Hub SDK:

```shell
pip install "flwr[simulation]>=1.47.0" dualstate-hub
```

The app was scaffolded with the Flower CLI:

```shell
flwr new @flwrlabs/quickstart-huggingface
```

This directory contains:

```shell
quickstart-ds-hub
├── quickstart_ds_hub
│   ├── __init__.py
│   ├── client_app.py   # Defines your ClientApp
│   ├── reporting.py    # Optional Hub run metrics and checkpoint reporting
│   ├── server_app.py   # Defines your ServerApp
│   └── task.py         # Defines your model, training and data loading
├── pyproject.toml      # Project metadata like dependencies and configs
└── README.md
```

### Install dependencies and project

Install the dependencies defined in `pyproject.toml` as well as the
`quickstart_ds_hub` package:

```bash
pip install -e .
```

With `uv`, select the PyTorch build with an extra and keep the same extra on
`uv run`:

```bash
uv sync --extra cpu     # CPU-only PyTorch
uv sync --extra cuda    # CUDA PyTorch
uv sync --extra rocm    # ROCm 7.2 PyTorch (Linux AMD GPUs)

# Run with the same extra, for example the CPU extra:
uv run --extra cpu flwr run . --stream
```

### Authenticate with DualState Hub

Public repository snapshots need no credentials. For private repositories and
uploads, mint a `dshub_...` token in the DualState Hub web interface and either
store it or export it in the shell:

```bash
ds_hub auth login --token dshub_your_token
# or
export DS_HUB_TOKEN=dshub_your_token
```

The SDK reads only its own `DS_HUB_*` variables and never reads `HF_*`. If a
repository is missing or credentials are invalid, the app fails fast with an
actionable message instead of falling back to Hugging Face Hub.

### Point at repositories on DualState Hub

The defaults point at the mirrored `prajjwal1/bert-tiny` model and
`stanfordnlp/imdb` dataset repositories. Override them under
`[tool.flwr.app.config]` or per run for another deployment:

```bash
flwr run . --run-config \
  "model-name=your-namespace/bert-tiny dataset-name=your-namespace/imdb" --stream
```

A dataset repository snapshot may contain parquet, JSON, JSONL, or CSV files. It
needs a `text` column and a `label` column; the dataset is partitioned IID across
the simulated clients.

## Run the Example

You can run your Flower project in both _simulation_ and _deployment_ mode
without making changes to the code. By default, `flwr run` uses the Simulation
Engine.

### Run with the Simulation Engine

```bash
flwr run . --stream
```

For NVIDIA CUDA or AMD ROCm, sync and run with the same extra:

```bash
# NVIDIA CUDA (PyTorch CUDA 13.2 wheels)
uv sync --extra cuda
uv run --extra cuda flwr run . --stream

# AMD ROCm (Linux, ROCm 7.2 wheels)
uv sync --extra rocm
uv run --extra rocm flwr run . --stream
```

On a multi-GPU host, give each simulated client one GPU instead of exposing
every GPU to every client:

```bash
uv run --extra rocm flwr run . --stream \
    --federation-config "num-supernodes=2 client-resources-num-gpus=1"
```

> [!TIP]
> This example runs faster when the `ClientApp`s have access to a GPU. If your
> system has one, adjust the simulation settings inline:

```bash
flwr run . --stream \
    --federation-config "num-supernodes=4 client-resources-num-cpus=4 client-resources-num-gpus=0.25"
```

The same values can be persisted with
`flwr federation simulation-config --client-resources-num-cpus=4 --client-resources-num-gpus=0.25`.

You can also override settings defined in `pyproject.toml`. For example:

```bash
flwr run . --run-config "batch-size=16 max-seq-length=128" --stream
```

### Push run metrics and checkpoints to DualState Hub

Set `push-to-hub = true` to create a federated simulation run, log the
aggregated metrics for each round, and upload per-round checkpoints through
`CheckpointReporter`:

```bash
export DS_HUB_TOKEN=dshub_your_token
flwr run . --stream --run-config \
  "push-to-hub=true checkpoint-repo=your-namespace/quickstart-ds-hub-flower run-organization=your-org"
```

Each round records `train_loss`, `train_accuracy`, `val_loss`, and
`val_accuracy` and uploads a `round-NNNN` checkpoint (`model.pt` and
`config.json`) into `checkpoint-repo`. If `checkpoint-repo` is omitted, the
checkpoint repository defaults to `<run namespace>/example-quickstart-ds-hub`.
Because labels are immutable and a checkpoint repository is attached to one
training run, use a fresh `checkpoint-repo` when re-running.

Every round upload keeps the client-averaged aggregate curve in the root
`history.csv` and `summary.json`, and adds one history per simulated client at
`nodes/<node-id>/history.csv` (with a matching `nodes/<node-id>/summary.json`),
where the node id is `client-<partition-id>` such as `client-0` or `client-1`.
Each node file uses the same `step,epoch,<scalars>` schema, steps restart at 1
each round, and that client's evaluation metrics are attached to its final step
row (clients may have different step counts). Manifest `files[]` entries for
both node files carry kind `metric`; root `manifest.metrics` and
`system.jsonl` stay aggregate/root-only. Read per-client curves by pulling the
round archive and opening `round-NNNN/nodes/client-0/history.csv` and
`round-NNNN/nodes/client-1/history.csv` alongside the root
`round-NNNN/history.csv`.

### Configuration

| Key | Default | Purpose |
| :-- | :-- | :-- |
| `num-server-rounds` | `5` | Federated rounds |
| `model-name` | `prajjwal1/bert-tiny` | Model repository id on DualState Hub |
| `model-revision` | `main` | Model revision |
| `dataset-name` | `stanfordnlp/imdb` | Dataset repository id on DualState Hub |
| `dataset-revision` | `main` | Dataset revision |
| `fraction-train` | `1.0` | Fraction of clients sampled for training |
| `fraction-evaluate` | `1.0` | Fraction of clients sampled for evaluation |
| `local-epochs` | `1` | Local epochs per round |
| `batch-size` | `32` | Per-client batch size |
| `max-seq-length` | `256` | Tokenization truncation length |
| `num-labels` | `2` | Classifier output size |
| `save-model` | `false` | Save the final state dict to `final_model.pt` |
| `push-to-hub` | `false` | Create a Hub run and push per-round metrics and checkpoints |
| `checkpoint-repo` | `""` | Checkpoint repository id (`namespace/name`; defaults to `<run namespace>/example-quickstart-ds-hub`) |
| `run-title` | `"Flower quickstart-ds-hub"` | Title for a newly created training run |
| `run-organization` | `""` | Organization namespace for a new run (defaults to the caller's personal namespace) |

### Run with the Deployment Engine

Follow Flower's
[how-to guide](https://flower.ai/docs/framework/how-to-run-flower-with-deployment-engine.html)
to run the same app with the Deployment Engine.

## Attribution

Adapted from Flower's quickstart Hugging Face example:
[`examples/quickstart-huggingface`](https://github.com/adap/flower/tree/main/examples/quickstart-huggingface)
(Flower Authors, Apache-2.0). The original example is licensed under the Apache
License, Version 2.0; see the [LICENSE](LICENSE) file in this directory.
