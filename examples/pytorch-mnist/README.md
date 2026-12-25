# PyTorch MNIST MLP

Framework id: `pytorch` · Mode: `local` · Entry script: [`train.py`](train.py)

A classic entry-level PyTorch example: train a two-layer MLP on a small MNIST
subset and upload one checkpoint snapshot per epoch through `CheckpointReporter`.

## What it demonstrates

- A plain PyTorch training loop with no `transformers` or `trl` dependency.
- `CheckpointReporter.log(...)` for `train_loss`, `val_loss`, and
  `val_accuracy` at each epoch.
- `CheckpointReporter.save(files=..., step=...)` at save boundaries, producing
  `upload-000001` and `upload-000002` on a local run.
- Reproducible training: fixed seed, one CPU thread, deterministic algorithms,
  fixed subset, and no shuffling.

## Dataset and model

- Dataset: first 6000 MNIST training images and first 1000 test images, loaded
  with `torchvision.datasets.MNIST` using the standard `(0.1307, 0.3081)`
  normalization. The first run downloads about 12 MB into
  `~/.cache/dualstate-hub-examples/mnist` (override with `DSHUB_EXAMPLES_DATA`).
- Model: `Flatten -> Linear(784, 128) -> ReLU -> Linear(128, 10)`.
- Training: 2 epochs, batch size 64, Adam with learning rate `1e-3`,
  cross-entropy loss, seed 42.

## Run

```bash
# from the DualStateHub-CLI repository root
uv run --project examples --group pytorch python examples/pytorch-mnist/train.py --dry-run
uv run --project examples --group pytorch python examples/pytorch-mnist/train.py \
  --organization dualstate-ai
```

Expected output on CPU Linux with the locked versions:

```text
epoch 1/2 | train_loss=0.6129 val_loss=0.4116 val_accuracy=0.8650
epoch 2/2 | train_loss=0.2839 val_loss=0.3588 val_accuracy=0.8880
uploaded upload-000001 (step 94)
uploaded upload-000002 (step 188)
run: run_...
repo: dualstate-ai/example-pytorch-mnist
```

## Uploaded artifacts

| Upload | Step | Files |
| :-- | :-- | :-- |
| `upload-000001` | 94 | `saved/epoch-001.pt`, `history.csv`, `summary.json`, `config.json` |
| `upload-000002` | 188 | `saved/epoch-002.pt`, `history.csv`, `summary.json`, `config.json` |

Both snapshots are PyTorch `state_dict` files with kind `checkpoint`. The
second upload's `history.csv` and `summary.json` contain both epochs; the first
contains only epoch 1. Labels come from the mode-aware default for local runs.

## Reproducibility

Two dry runs produce identical metrics and identical `epoch-001.pt` and
`epoch-002.pt` SHA-256 digests. The uploaded `config.json` records the epoch,
batch, optimizer, and seed settings plus the installed `torch` and
`torchvision` versions.
