---
tags: [llm, fine-tuning, lora, federated]
dataset: [instruction]
framework: [transformers, peft, trl, bitsandbytes, dualstate-hub]
---

# Federated LLM Fine-tuning with Flower and DualState Hub (Flowertune LLM Example)

This example performs federated LoRA fine-tuning of a small causal language
model with Flower, `transformers`, `peft`, `trl` (`SFTTrainer`), and
`bitsandbytes` 4-bit quantization. The base model, tokenizer files, and
instruction dataset are pulled from [DualState Hub](https://hub.dualstate.eu)
through the `dualstate-hub` Python SDK and loaded from the local snapshot paths
with `local_files_only=True`; no Hugging Face Hub access is used.

After the final aggregation round, the `ServerApp` saves the global LoRA adapter.
When `push-to-hub = true`, it records a federated simulation run with per-round
metrics and checkpoints and publishes the final adapter back to DualState Hub
with the SDK.

The example is adapted from Flower's
[`flowertune-llm`](https://github.com/adap/flower/tree/main/examples/flowertune-llm)
example, with the Hugging Face Hub loading replaced by DualState Hub SDK
snapshots and the Flower app structure scaffolded with
`flwr new @flwrlabs/quickstart-huggingface`.

## Set up the project

### Fetch the app

Install Flower and the DualState Hub SDK:

```shell
pip install "flwr[simulation]>=1.47.0" dualstate-hub
```

This directory contains:

```shell
flowertune-llm-ds-hub
├── flowertune_llm_ds_hub
│   ├── __init__.py
│   ├── client_app.py   # Defines your ClientApp
│   ├── dataset.py      # Loads and partitions the local dataset snapshot
│   ├── hub.py          # DualState Hub snapshot resolution and adapter push
│   ├── models.py       # LoRA model construction and helpers
│   ├── reporting.py    # Optional Hub run metrics and checkpoint reporting
│   └── server_app.py   # Defines your ServerApp
├── pyproject.toml      # Project metadata, dependencies, and configs
└── README.md
```

### Install dependencies and project

Install the dependencies defined in `pyproject.toml` as well as the
`flowertune_llm_ds_hub` package:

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
uv run --extra cpu flwr run . --stream --run-config "model.quantization=0 train.bf16=false"
```

### Authenticate with DualState Hub

Public repository snapshots need no credentials. For private repositories and
pushing the final adapter, mint a `dshub_...` token in the DualState Hub web
interface and either store it or export it:

```bash
ds_hub auth login --token dshub_your_token
# or
export DS_HUB_TOKEN=dshub_your_token
```

The SDK reads only `DS_HUB_*` variables and never reads `HF_*`. Missing
credentials or repository ids fail fast with an actionable message.

The default repositories are `HuggingFaceTB/SmolLM2-135M-Instruct` for the base
model and `flwrlabs/code-alpaca-20k` for the instruction dataset. Point
`model.name`, `dataset.name`, and `dataset.eval-name` at the repositories
available in your deployment, for example:

```bash
flwr run . --run-config \
  "model.name=your-namespace/smollm2-135m dataset.name=your-namespace/code-alpaca-20k dataset.eval-name=your-namespace/mbpp" \
  --stream
```

If your deployment has no separate evaluation dataset, add
`strategy.fraction-evaluate=0.0` to skip evaluation.

A dataset repository snapshot may contain parquet, JSON, JSONL, or CSV files.
Rows with a single `text` column are used directly; rows with
`instruction`/`response` (or `output`, `completion`, `code`, with optional
`input`/`context`) are formatted into an instruction/response prompt.

Evaluation uses the frozen `validation` split of a separate dataset repository
(`google-research-datasets/mbpp`, `full` config, first 64 rows) and never
carves validation rows out of the training split. The selected rows are
partitioned across clients, so each row is evaluated once per round.

## Run the Example

### Run with the Simulation Engine

```bash
# Default config uses 4-bit quantization; run on a GPU federation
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

On a multi-GPU host, assign one GPU per simulated client so each client sees a
single device:

```bash
uv run --extra rocm flwr run . --stream \
    --federation-config "num-supernodes=2 client-resources-num-gpus=1"
```

To simulate clients sharing a GPU, pass the simulation settings inline:

```bash
flwr run . --stream \
    --federation-config "num-supernodes=2 client-resources-num-gpus=0.5"
```

The same values can be persisted with
`flwr federation simulation-config --num-supernodes=2 --client-resources-num-gpus=0.5`.

On CPU, set `model.quantization=0` and keep `train.bf16=false`:

```bash
flwr run . --run-config "model.quantization=0 train.bf16=false" --stream
```

Override any setting from `pyproject.toml` with `--run-config`:

```bash
flwr run . --run-config \
  "num-server-rounds=3 model.lora.r=16 model.lora.alpha=32 train.max-steps=8" \
  --stream
```

### Push metrics, checkpoints, and the final LoRA adapter to DualState Hub

Set `push-to-hub = true` and point `output-repo` at the target `namespace/name`
model repository for the final adapter. The server validates credentials and
the repository ids before training starts, creates a federated simulation run,
logs `train_loss` and `val_loss` for each round, uploads per-round adapter
checkpoints to `checkpoint-repo` through `CheckpointReporter`, and after the
last round publishes `final-adapter/` (Peft `adapter_model.safetensors` and
`adapter_config.json`) to `output-repo`:

```bash
export DS_HUB_TOKEN=dshub_your_token
flwr run . --run-config \
  "push-to-hub=true output-repo=your-namespace/flowertune-llm-lora checkpoint-repo=your-namespace/flowertune-llm-ds-hub-flower run-organization=your-org" \
  --stream
```

If `checkpoint-repo` is omitted, the checkpoint repository defaults to
`<run namespace>/example-flowertune-llm-ds-hub`. Because labels are immutable
and a checkpoint repository is attached to one training run, use a fresh
`checkpoint-repo` when re-running.

Each round upload keeps the client-averaged aggregate curve in the root
`history.csv` and `summary.json` and adds one history per simulated client at
`nodes/<node-id>/history.csv` (with a matching `nodes/<node-id>/summary.json`),
using `client-<partition-id>` ids such as `client-0` and `client-1`. Node rows
record each local training step (`train_loss`, and `learning_rate`/`grad_norm`
when logged), steps restart at 1 each round, and that client's validation loss
is attached to its final step row; clients may have different step counts.
Manifest `files[]` entries for both node files carry kind `metric`; root
`manifest.metrics` and `system.jsonl` stay aggregate/root-only. Read per-client
curves by pulling the round archive and opening
`round-NNNN/nodes/client-0/history.csv` and
`round-NNNN/nodes/client-1/history.csv` alongside the root
`round-NNNN/history.csv`.

When `push-to-hub` is false, the adapter is still saved under
`results/<timestamp>/final-adapter/` locally.

### Configuration

| Key | Default | Purpose |
| :-- | :-- | :-- |
| `num-server-rounds` | `10` | Federated rounds |
| `model.name` | `HuggingFaceTB/SmolLM2-135M-Instruct` | Base model repository id on DualState Hub |
| `model.revision` | `main` | Model revision |
| `model.quantization` | `4` | `4`, `8`, or `0` (no bitsandbytes quantization) |
| `model.dtype` | `auto` | `auto`, `float32`, `float16`, or `bfloat16` |
| `model.gradient-checkpointing` | `true` | Enable gradient checkpointing |
| `model.lora.r` | `8` | LoRA rank |
| `model.lora.alpha` | `16` | LoRA alpha |
| `model.lora.dropout` | `0.05` | LoRA dropout |
| `model.lora.target-modules` | all projections | Comma-separated target modules |
| `model.lora.use-dora` | `false` | Use DoRA instead of LoRA |
| `dataset.name` | `flwrlabs/code-alpaca-20k` | Instruction dataset repository id |
| `dataset.revision` | `main` | Dataset revision |
| `dataset.split` | `train` | Split name hint for snapshot files |
| `dataset.seed` | `42` | IID partition shuffle seed |
| `dataset.eval-name` | `google-research-datasets/mbpp` | Frozen validation dataset repository id |
| `dataset.eval-revision` | `main` | Validation dataset revision |
| `dataset.eval-config` | `full` | Dataset config directory for the validation split |
| `dataset.eval-split` | `validation` | Frozen validation split name |
| `dataset.eval-samples` | `64` | Number of frozen validation rows evaluated |
| `train.epochs` | `1` | SFT epochs per round |
| `train.max-steps` | `16` | Optimizer steps per round (`-1` for full epochs) |
| `train.batch-size` | `4` | Per-device train batch size |
| `train.evaluate-batch-size` | `8` | Per-device eval batch size |
| `train.gradient-accumulation-steps` | `1` | Gradient accumulation steps |
| `train.seq-length` | `512` | Maximum sequence length |
| `train.learning-rate-max` | `2e-4` | Cosine schedule maximum learning rate |
| `train.learning-rate-min` | `1e-6` | Cosine schedule minimum learning rate |
| `train.logging-steps` | `1` | Logging interval |
| `train.bf16` | `false` | Use bfloat16 training |
| `train.activation-checkpointing` | `false` | Enable TRL activation checkpointing |
| `train.seed` | `42` | Training seed |
| `strategy.fraction-train` | `1.0` | Fraction of clients sampled for training |
| `strategy.fraction-evaluate` | `1.0` | Fraction of clients sampled for evaluation |
| `output-dir` | `results` | Local output root for round and final artifacts |
| `push-to-hub` | `false` | Record a Hub run with metrics and checkpoints and publish the final adapter |
| `output-repo` | `""` | Target model repository id (`namespace/name`; required when `push-to-hub = true`) |
| `checkpoint-repo` | `""` | Checkpoint repository id (`namespace/name`; defaults to `<run namespace>/example-flowertune-llm-ds-hub`) |
| `run-title` | `"Flower flowertune-llm-ds-hub"` | Title for a newly created training run |
| `run-organization` | `""` | Organization namespace for a new run (defaults to the caller's personal namespace) |
| `output-private` | `false` | Create the target repository as private |

### Run with the Deployment Engine

Follow Flower's
[how-to guide](https://flower.ai/docs/framework/how-to-run-flower-with-deployment-engine.html)
to run the same app with the Deployment Engine.

## Attribution

Adapted from Flower's [`flowertune-llm`](https://github.com/adap/flower/tree/main/examples/flowertune-llm)
example (Flower Authors, Apache-2.0) and scaffolded with
`flwr new @flwrlabs/quickstart-huggingface`. The original example is licensed
under the Apache License, Version 2.0; see the [LICENSE](LICENSE) file in this
directory.
