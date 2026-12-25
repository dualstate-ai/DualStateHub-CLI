# pytorch-mnist

A canonical local training run in plain PyTorch: a two-layer MLP trained on the
full official MNIST dataset, with deterministic data order and three uploaded
checkpoint snapshots.

## Dataset and split

- **Dataset:** MNIST, downloaded through torchvision from the pinned mirror
  (`https://ossci-datasets.s3.amazonaws.com/mnist/`) into the shared cache
  `~/.cache/dualstate-hub-examples/mnist` or `DSHUB_EXAMPLES_DATA`.
- **Split:** the official MNIST training split (60,000 images) for training and
  the official test split (10,000 images) as held-out validation. Nothing is
  carved out of training.

## Training

- Model: `Flatten -> Linear(784, 512) -> ReLU -> Linear(512, 10)` (state_dict
  snapshots are portable `.pt` files).
- Optimizer: Adam, learning rate `1e-3`, batch size 128, 10 epochs.
- Determinism: seed 42, one CPU thread, `torch.use_deterministic_algorithms`,
  no data shuffling, fixed torchvision CPU pins.
- Metrics logged every epoch: `train_loss`, `val_loss`, `train_accuracy`,
  `val_accuracy`. `primary_metric` is declared as `val_accuracy`.
- Snapshots saved and uploaded at epochs 2, 5 and 10.

Reference final epoch (10/10) on CPU:

| Metric | Value |
| :-- | :-- |
| `train_loss` | 0.0165 |
| `val_loss` | 0.0933 |
| `train_accuracy` | 0.9944 |
| `val_accuracy` | 0.9783 |

CPU runtime is about 40 seconds for the canonical run.

## Commands

From the repository root:

```bash
# canonical dry run (downloads MNIST once, no hub upload)
uv run --project examples --group pytorch python examples/pytorch-mnist/train.py --dry-run

# offline quick smoke run with a tiny local IDX fixture
DSHUB_EXAMPLES_DATA=/path/to/fixture \
  uv run --project examples --group pytorch python examples/pytorch-mnist/train.py --quick --dry-run

# live run (requires DS_HUB_TOKEN)
uv run --project examples --group pytorch python examples/pytorch-mnist/train.py \
  --organization dualstate-ai
```

The default checkpoint repository is `<run namespace>/example-pytorch-mnist`.
Use `--output-dir` to keep the `.pt` snapshots; see the catalogue
[`../README.md`](../README.md) for all common options.
