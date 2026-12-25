# Custom linear regression

Framework id: `custom` · Mode: `local` · Entry script:
[`train.py`](train.py)

A dependency-free entry-level trainer: fit a line to a deterministic synthetic
dataset with full-batch gradient descent in pure Python, then upload the learned
parameters and metrics through `CheckpointReporter`. It shows the `custom`
catalogue path for trainers written without an ML framework or in another
language.

## What it demonstrates

- The `custom` framework id with trainer identity recorded in
  `metadata.trainer` and `metadata.framework_version`.
- A hand-written training loop that logs 200 epoch rows with
  `CheckpointReporter.log(...)`.
- Uploading a model artifact through the reporter `artifacts` map so
  `model.json` is recorded with kind `checkpoint`.
- A local run with label `upload-000001` and manifest step 200.

## Dataset and model

- Dataset: 40 training and 10 validation points generated with Python's
  `random.Random(42)` from `y = 3x + 2 + N(0, 0.5)`.
- Model: slope and intercept starting at 0, updated with full-batch gradient
  descent for 200 epochs at learning rate `0.05`.

## Run

The custom example needs no extra dependency group:

```bash
# from the DualStateHub-CLI repository root
uv run --project examples python examples/custom-linear-regression/train.py --dry-run
uv run --project examples python examples/custom-linear-regression/train.py \
  --organization dualstate-ai
```

Expected output:

```text
slope=2.9685 intercept=1.9055
train_mse=0.1741
val_mse=0.5472
val_r2=0.9734
uploaded upload-000001
run: run_...
repo: dualstate-ai/example-custom-linear-regression
```

## Uploaded artifacts

| Upload | Step | Files |
| :-- | :-- | :-- |
| `upload-000001` | 200 | `extra/model.json` (kind `checkpoint`), `history.csv`, `summary.json`, `config.json` |

`extra/model.json` contains `{"slope": ..., "intercept": ...}`. The 200-row
`history.csv` carries `train_mse`, `val_mse`, and `val_r2` per epoch, so the
run page graphs show convergence.

## Reproducibility

The metrics, parameters, and `model.json` are identical across reruns on the
same Python version. The uploaded `config.json` records the dataset
parameters, epochs, learning rate, seed, Python version, and the fact that the
example uses only the standard library and the SDK.
