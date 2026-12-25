# custom-mnist-mlp

A canonical local training run with no ML framework: a two-layer MLP written in
NumPy and trained with Adam on the full official MNIST dataset, with four saved
`model.npz` snapshots.

## Dataset and split

- **Dataset:** MNIST IDX files parsed with the Python standard library (`urllib`,
  `gzip`, `struct`) and NumPy.
- **Source and integrity:** archives are downloaded from the pinned mirror
  `https://ossci-datasets.s3.amazonaws.com/mnist/` and verified with SHA-256
  before use:

  | File | SHA-256 |
  | :-- | :-- |
  | `train-images-idx3-ubyte.gz` | `440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609` |
  | `train-labels-idx1-ubyte.gz` | `3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c` |
  | `t10k-images-idx3-ubyte.gz` | `8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6` |
  | `t10k-labels-idx1-ubyte.gz` | `f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6` |

- **Shared cache:** files live under `DSHUB_EXAMPLES_DATA` (default
  `~/.cache/dualstate-hub-examples/mnist`) in `MNIST/raw`. The loader extracts
  the uncompressed IDX files there too, so `pytorch-mnist` (torchvision) reuses
  the same cached files without the NumPy example depending on torchvision.
- **Split:** the official MNIST training split (60,000 images) for training and
  the official test split (10,000 images) as held-out validation.

## Training

- Model: two-layer MLP `784 -> 256 -> 10` with ReLU and softmax cross-entropy.
- Optimizer: Adam (`beta1=0.9`, `beta2=0.999`, `eps=1e-8`), learning rate
  `1e-3`, batch size 64, 10 epochs, deterministic per-epoch permutations with
  seed 42.
- Metrics logged every epoch: `train_loss`, `val_loss`, `train_accuracy`,
  `val_accuracy`. `primary_metric` is declared as `val_accuracy`.
- Snapshots saved and uploaded at epochs 2, 5, 8 and 10 as `model.npz`
  (`np.savez`, verified loadable with `np.load(..., allow_pickle=False)`), with
  `model_config.json`.
- `metadata.trainer` is `numpy-mlp` and `metadata.framework_version` is the
  NumPy version.

Reference final epoch (10/10):

| Metric | Value |
| :-- | :-- |
| `train_loss` | 0.0119 |
| `val_loss` | 0.0640 |
| `train_accuracy` | 0.9967 |
| `val_accuracy` | 0.9825 |

CPU runtime is about 10 seconds for the canonical run.

## Commands

From the repository root:

```bash
# canonical dry run (downloads MNIST once, no hub upload)
uv run --project examples --group custom python examples/custom-mnist-mlp/train.py --dry-run

# offline quick smoke run with a tiny local IDX fixture
DSHUB_EXAMPLES_DATA=/path/to/fixture \
  uv run --project examples --group custom python examples/custom-mnist-mlp/train.py --quick --dry-run

# live run (requires DS_HUB_TOKEN)
uv run --project examples --group custom python examples/custom-mnist-mlp/train.py \
  --organization dualstate-ai
```

The default checkpoint repository is `<run namespace>/example-custom-mnist-mlp`.
Use `--output-dir` to keep the `epoch-NNN/model.npz` snapshots; see the
catalogue [`../README.md`](../README.md) for all common options.
