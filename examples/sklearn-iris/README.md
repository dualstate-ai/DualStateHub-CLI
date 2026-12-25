# scikit-learn Iris logistic regression

Framework id: `sklearn` · Mode: `local` · Entry script: [`train.py`](train.py)

A classic entry-level scikit-learn example: fit a scaled logistic regression on
the built-in Iris dataset and upload the fitted pipeline, config, report, and
metrics through `CheckpointReporter`.

## What it demonstrates

- A standard scikit-learn `Pipeline` and `train_test_split`.
- `CheckpointReporter.log(...)` with `train_accuracy`, `val_accuracy`,
  `val_macro_f1`, and `val_log_loss`.
- A single local upload with label `upload-000001`.
- A portable `skops` model, a JSON config, and a plain-text classification report.

## Dataset and model

- Dataset: `sklearn.datasets.load_iris`, 150 rows, 80/20 stratified split with
  `random_state=42`.
- Model: `StandardScaler` followed by `LogisticRegression(max_iter=1000)`,
  `random_state=42`.

## Run

```bash
# from the DualStateHub-CLI repository root
uv run --project examples --group sklearn python examples/sklearn-iris/train.py --dry-run
uv run --project examples --group sklearn python examples/sklearn-iris/train.py \
  --organization dualstate-ai
```

Expected output:

```text
train_accuracy=0.9583
val_accuracy=0.9333
val_macro_f1=0.9333
val_log_loss=0.1740
uploaded upload-000001
run: run_...
repo: dualstate-ai/example-sklearn-iris
```

Pass `--output-dir ./iris-out` to keep `model.skops`, `model_config.json`, and
`classification_report.txt` locally for inspection.

## Uploaded artifacts

| Upload | Step | Files |
| :-- | :-- | :-- |
| `upload-000001` | 1 | `saved/model.skops` (kind `checkpoint`), `saved/model_config.json` (kind `config`), `saved/classification_report.txt` (kind `log`), `history.csv`, `summary.json`, `config.json` |

The example does not upload a `joblib` artifact. A fitted scikit-learn pipeline
dumped with `joblib` embeds raw NumPy array buffers between pickle chunks, so the
hub pickle walker treats it as a partial read and the repository settles
`unscanned`. `model.skops` is the portable format that keeps the repository
scannable; see the security scanning notes in the
[catalogue README](../README.md#artifact-formats-and-security-scanning).

## Reproducibility

The metrics, `model_config.json`, and classification report are identical across
reruns. `model.skops` is a zip archive with embedded timestamp and member-name
metadata, so its bytes vary between runs while the fitted pipeline and
predictions are identical. The uploaded `config.json` records the seed, split,
and installed `scikit-learn` and `skops` versions.
