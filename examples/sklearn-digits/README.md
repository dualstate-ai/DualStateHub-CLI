# sklearn-digits

A canonical local training run in scikit-learn: a `StandardScaler` plus
`SGDClassifier(loss="log_loss")` trained online over deterministically shuffled
epochs on the built-in digits dataset, with four saved `model.skops` snapshots.

## Dataset and frozen split

- **Dataset:** `sklearn.datasets.load_digits()` (1,797 8x8 images, 10 classes).
- **Split:** the committed [`frozen_split.json`](frozen_split.json) holds fixed
  stratified 80/20 indices generated with seed 42: 1,437 training indices and
  360 validation indices, with per-class counts recorded in the file. The
  training script only loads this file; it never calls `train_test_split`.
- **Preprocessing:** `StandardScaler` is fit on the training indices only and
  then applied to the validation indices. No scaler sees validation data.

## Training

- Model: `Pipeline([("scaler", StandardScaler), ("clf", SGDClassifier(loss="log_loss"))])`.
- Classifier settings: `alpha=1e-4`, `learning_rate="constant"`, `eta0=0.02`,
  seed 42; deterministic per-epoch shuffles with `batch_size=32` over
  `partial_fit` calls, 20 epochs.
- Metrics logged every epoch: `train_loss`, `val_loss`, `train_accuracy`,
  `val_accuracy`, `val_macro_f1`. `primary_metric` is declared as
  `val_accuracy`; `metric_meta` labels `train_loss` and `val_loss` as train and
  validation log loss.
- Snapshots saved and uploaded at epochs 5, 10, 15 and 20. Each snapshot is a
  self-contained pipeline saved with `skops.io.dump` as `model.skops`, plus
  `model_config.json` and `classification_report.txt`.

Reference final epoch (20/20):

| Metric | Value |
| :-- | :-- |
| `train_loss` | 0.1209 |
| `val_loss` | 0.2172 |
| `train_accuracy` | 0.9868 |
| `val_accuracy` | 0.9750 |
| `val_macro_f1` | 0.9748 |

CPU runtime is about 3 seconds for the canonical run.

## Commands

From the repository root:

```bash
# canonical dry run (no hub upload)
uv run --project examples --group sklearn python examples/sklearn-digits/train.py --dry-run

# quick offline smoke run
uv run --project examples --group sklearn python examples/sklearn-digits/train.py --quick --dry-run

# live run (requires DS_HUB_TOKEN)
uv run --project examples --group sklearn python examples/sklearn-digits/train.py \
  --organization dualstate-ai
```

The default checkpoint repository is `<run namespace>/example-sklearn-digits`.
Use `--output-dir` to keep the `epoch-NNN/model.skops` snapshots; see the
catalogue [`../README.md`](../README.md) for all common options.
