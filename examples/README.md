# Examples catalogue

Reproducible training examples for the `dualstate-hub` Python SDK. The local
trainers in [Local trainers](#local-trainers) train on real public datasets with
frozen held-out splits, record the canonical metric contract, write loadable
checkpoint snapshots, and push uploads through `CheckpointReporter`, so runs,
metrics, and artifacts are visible in DualState Hub. The
[Flower federated learning apps](#flower-federated-learning-apps) cover
simulation and federated workflows.

## Local trainers

| Example | Framework id | Task | Dataset and split | Uploads per run | CPU time | Final val_accuracy |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| [pytorch-mnist](pytorch-mnist/README.md) | `pytorch` | 512-unit MLP (784 -> 512 -> 10) | Official MNIST 60,000 train / 10,000 test | 3 (epochs 2, 5, 10) | ~40 s | 0.9783 |
| [sklearn-digits](sklearn-digits/README.md) | `sklearn` | StandardScaler + SGDClassifier log-loss | Built-in digits 1,797 samples, committed frozen split 1,437 / 360 | 4 (epochs 5, 10, 15, 20) | ~3 s | 0.9750 |
| [custom-mnist-mlp](custom-mnist-mlp/README.md) | `custom` | Two-layer NumPy MLP (784 -> 256 -> 10) with Adam | Official MNIST 60,000 train / 10,000 test | 4 (epochs 2, 5, 8, 10) | ~10 s | 0.9825 |

The three local trainers use `mode="local"`. Local runs get `upload-NNNNNN`
labels from the mode-aware default, never `round-NNNN` labels, so they render
as normal local runs rather than federated rounds.

## Canonical metric contract

Every local trainer logs `train_loss`, `val_loss`, `train_accuracy` and
`val_accuracy` for every epoch; `sklearn-digits` also logs `val_macro_f1`.
Each local trainer declares `primary_metric="val_accuracy"` through
`CheckpointReporter`, so the hub adaptive Run metrics panel leads with
validation accuracy and plots it together with its training companion.

`sklearn-digits` also declares explicit `metric_meta` labels for its log-loss
keys:

```json
{
  "train_loss": { "label": "Train log loss", "role": "loss", "split": "train", "direction": "lower" },
  "val_loss": { "label": "Validation log loss", "role": "loss", "split": "val", "direction": "lower" }
}
```

## Frozen splits

- **Official MNIST split:** `pytorch-mnist` and `custom-mnist-mlp` train on the
  60,000-image official training split and evaluate on the 10,000-image official
  test split. Neither example carves a validation subset from training.
- **Digits frozen split:** `sklearn-digits` loads the committed
  [`sklearn-digits/frozen_split.json`](sklearn-digits/frozen_split.json) with
  fixed stratified 80/20 indices (seed 42, 1,437 train / 360 validation). The
  `StandardScaler` is fit on the training indices only.

## Environment

The local trainer environment uses Python 3.12 or newer and
[uv](https://docs.astral.sh/uv/), pinned in
[`examples/pyproject.toml`](pyproject.toml) and [`examples/uv.lock`](uv.lock).
Run every local trainer command from the repository root.

`pytorch-mnist` uses the `pytorch` group, `sklearn-digits` the `sklearn` group,
and `custom-mnist-mlp` the `custom` group (pinned NumPy only):

```bash
uv run --project examples --group pytorch python examples/pytorch-mnist/train.py --dry-run
uv run --project examples --group sklearn python examples/sklearn-digits/train.py --dry-run
uv run --project examples --group custom python examples/custom-mnist-mlp/train.py --dry-run
```

A dry run trains locally and prints the reference metrics without a token or
any upload. The official MNIST archives are downloaded on the first canonical
run from `https://ossci-datasets.s3.amazonaws.com/mnist/` with SHA-256
verification into the shared cache `~/.cache/dualstate-hub-examples/mnist` (or
`DSHUB_EXAMPLES_DATA`). The PyTorch and NumPy examples reuse the same cached
`MNIST/raw` files.

Every local trainer also accepts `--quick` for offline smoke tests. With
`--quick` the two MNIST examples read tiny uncompressed IDX files placed in
`DSHUB_EXAMPLES_DATA/MNIST/raw` and run two short epochs with small models;
`sklearn-digits` runs two epochs on the same frozen split. No dataset download
occurs in quick mode.

## Run against DualState Hub

Authenticate with a hub token (see
[`docs/GETTING_STARTED.md`](../docs/GETTING_STARTED.md)), then run a local
trainer. Without `--organization`, the run and default checkpoint repository
live in your personal namespace.

```bash
export DS_HUB_TOKEN=dshub_your_token

uv run --project examples --group custom python examples/custom-mnist-mlp/train.py \
  --organization dualstate-ai

uv run --project examples --group sklearn python examples/sklearn-digits/train.py \
  --organization dualstate-ai

uv run --project examples --group pytorch python examples/pytorch-mnist/train.py \
  --organization dualstate-ai
```

Default repository names are `example-pytorch-mnist`, `example-sklearn-digits`
and `example-custom-mnist-mlp` under the run namespace.

Common options on all three scripts:

| Option | Meaning |
| :-- | :-- |
| `--run-id RUN_ID` | Upload to an existing training run instead of creating a new one. Pass `--repo` too when that run already has a repository. |
| `--repo NS/NAME` | Checkpoint repository id. Default: `<run namespace>/<example repo name>`. |
| `--organization ORG` | Organization namespace for a new run. Default: your personal namespace. |
| `--title TEXT` | Title for a newly created run. |
| `--output-dir PATH` | Keep the local model snapshots in `PATH` instead of a temporary directory. |
| `--quick` | Short offline smoke run (tiny local fixture for MNIST, fewer epochs). |
| `--dry-run` | Train and print metrics locally; never calls the API. |

All examples accept the standard SDK environment variables, including
`DS_HUB_ENDPOINT`, `DS_HUB_OCI`, `DS_HUB_HOME`, and `DS_HUB_TOKEN`.

## Flower federated learning apps

Two standalone Flower (`flwr`) apps live next to the local trainers. They use
the modern Flower Message API and load models, tokenizers, and datasets from
DualState Hub snapshots through the `dualstate-hub` SDK instead of Hugging Face
Hub. Install each app from its own directory with `uv`; use `--extra cpu` for
CPU, or `--extra cuda` / `--extra rocm` for NVIDIA or AMD GPU builds (see each
app README for details).

| App | Task | DualState Hub usage |
| :-- | :-- | :-- |
| [quickstart-ds-hub](quickstart-ds-hub/README.md) | Federated sequence classification with a BERT-tiny model on an IMDB-style dataset | Downloads model and dataset snapshots via the SDK; partitions the dataset IID across clients; optionally records run metrics and per-round checkpoints |
| [flowertune-llm-ds-hub](flowertune-llm-ds-hub/README.md) | Federated LLM LoRA fine-tuning with `transformers`, `peft`, `trl`, and `bitsandbytes` | Downloads base model and dataset via the SDK; optionally records run metrics and per-round checkpoints and pushes the final global LoRA adapter back to DualState Hub |

Both apps accept `push-to-hub=true` to create a federated `simulation` run, log
canonical per-round metrics, and upload immutable `round-NNNN` checkpoints
through `CheckpointReporter`. Flowertune also publishes the final adapter to
`output-repo`. Omit `push-to-hub` to run without creating a Hub run.

Each pushed round keeps the client-averaged aggregate in root `history.csv` and
`summary.json` and adds per-client histories at
`nodes/<node-id>/history.csv` and `nodes/<node-id>/summary.json` (for example
`client-0`, `client-1`), all declared as kind `metric` in the upload manifest.
The node files use the same `step,epoch,<scalars>` schema with steps restarting
at 1 each round; each client's eval metrics land on its own final step row.

```bash
# Quickstart (CPU), with optional Hub metrics and checkpoint push
cd examples/quickstart-ds-hub
uv sync --extra cpu
uv run --extra cpu flwr run . --stream \
  --run-config 'push-to-hub=true checkpoint-repo="your-namespace/quickstart-ds-hub-flower"'

# Federated LLM fine-tuning (LoRA) on CPU, with optional metrics, checkpoints, and adapter push
cd examples/flowertune-llm-ds-hub
uv sync --extra cpu
uv run --extra cpu flwr run . --stream \
  --run-config 'model.quantization=0 train.bf16=false push-to-hub=true output-repo="your-namespace/flowertune-llm-lora" checkpoint-repo="your-namespace/flowertune-llm-ds-hub-flower"'
```

Both apps are adapted from Flower's examples
([`quickstart-huggingface`](https://github.com/adap/flower/tree/main/examples/quickstart-huggingface)
and [`flowertune-llm`](https://github.com/adap/flower/tree/main/examples/flowertune-llm));
see their READMEs for configuration, authentication, and attribution.
