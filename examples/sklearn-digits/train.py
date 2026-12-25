#!/usr/bin/env python3
"""Train a scikit-learn digit classifier on the built-in digits dataset.

The canonical run loads the committed frozen stratified split
(`frozen_split.json`), fits StandardScaler on the training split only, and
trains an SGDClassifier(loss="log_loss") with partial_fit over deterministically
shuffled epochs. Snapshots are self-contained StandardScaler + SGDClassifier
pipelines saved in the portable skops format at epochs 5, 10, 15 and 20.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import tempfile
from pathlib import Path

from dualstate_hub import DualStateApi
from dualstate_hub.training import CheckpointReporter

FRAMEWORK = "sklearn"
MODE = "local"
EXAMPLE_ID = "sklearn-digits"
DEFAULT_TITLE = "scikit-learn digits SGD log-loss (canonical example)"
DEFAULT_REPO = "example-sklearn-digits"
PRIMARY_METRIC = "val_accuracy"
SPLIT_FILE = Path(__file__).with_name("frozen_split.json")
METRIC_META = {
    "train_loss": {
        "label": "Train log loss",
        "role": "loss",
        "split": "train",
        "direction": "lower",
    },
    "val_loss": {
        "label": "Validation log loss",
        "role": "loss",
        "split": "val",
        "direction": "lower",
    },
}

SEED = 42
EPOCHS = 20
BATCH_SIZE = 32
ALPHA = 1e-4
ETA0 = 0.02
UPLOAD_EPOCHS = (5, 10, 15, 20)
QUICK_EPOCHS = 2
QUICK_BATCH_SIZE = 32
QUICK_UPLOAD_EPOCHS = (1, 2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id", help="Existing training run id; creates a new run when omitted."
    )
    parser.add_argument(
        "--repo",
        help=f"Checkpoint repository as namespace/name (default: <run namespace>/{DEFAULT_REPO}).",
    )
    parser.add_argument(
        "--organization",
        help="Organization namespace for a newly created run (default: personal namespace).",
    )
    parser.add_argument("--title", default=DEFAULT_TITLE, help="Title for a newly created run.")
    parser.add_argument(
        "--output-dir",
        help="Directory for local model snapshots (default: a temporary directory).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Train for a shorter smoke run with fewer epochs and uploads.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Train and print metrics without contacting DualState Hub.",
    )
    return parser


def _load_sklearn():
    import numpy as np
    import skops.io as sio
    from sklearn.datasets import load_digits
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return (
        np,
        sio,
        load_digits,
        SGDClassifier,
        accuracy_score,
        classification_report,
        f1_score,
        log_loss,
        Pipeline,
        StandardScaler,
    )


def train(
    out_dir: Path, *, quick: bool
) -> tuple[list[dict[str, float | int]], dict[int, Path], dict[str, object]]:
    (
        np,
        sio,
        load_digits,
        SGDClassifier,
        accuracy_score,
        classification_report,
        f1_score,
        log_loss,
        Pipeline,
        StandardScaler,
    ) = _load_sklearn()

    epochs = QUICK_EPOCHS if quick else EPOCHS
    batch_size = QUICK_BATCH_SIZE if quick else BATCH_SIZE
    upload_epochs = set(QUICK_UPLOAD_EPOCHS if quick else UPLOAD_EPOCHS)

    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    digits = load_digits()
    x_all = digits.data.astype(np.float64)
    y_all = digits.target.astype(int)
    train_idx = np.asarray(split["train_indices"], dtype=int)
    val_idx = np.asarray(split["val_indices"], dtype=int)
    x_train = x_all[train_idx]
    y_train = y_all[train_idx]
    x_val = x_all[val_idx]
    y_val = y_all[val_idx]

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    classes = np.arange(10, dtype=int)
    classifier = SGDClassifier(
        loss="log_loss",
        alpha=ALPHA,
        learning_rate="constant",
        eta0=ETA0,
        random_state=SEED,
    )
    rng = np.random.RandomState(SEED)

    history: list[dict[str, float | int]] = []
    snapshots: dict[int, Path] = {}
    updates = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x_train_scaled))
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            classifier.partial_fit(x_train_scaled[batch], y_train[batch], classes=classes)
            updates += 1
        train_proba = classifier.predict_proba(x_train_scaled)
        val_proba = classifier.predict_proba(x_val_scaled)
        train_pred = train_proba.argmax(axis=1)
        val_pred = val_proba.argmax(axis=1)
        row = {
            "step": updates,
            "epoch": epoch,
            "train_loss": float(log_loss(y_train, train_proba, labels=classes)),
            "val_loss": float(log_loss(y_val, val_proba, labels=classes)),
            "train_accuracy": float(accuracy_score(y_train, train_pred)),
            "val_accuracy": float(accuracy_score(y_val, val_pred)),
            "val_macro_f1": float(f1_score(y_val, val_pred, average="macro")),
        }
        history.append(row)
        if epoch in upload_epochs:
            epoch_dir = out_dir / f"epoch-{epoch:03d}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            pipeline = Pipeline([("scaler", scaler), ("clf", classifier)])
            sio.dump(pipeline, epoch_dir / "model.skops")
            epoch_config = {
                "dataset": "sklearn.datasets.load_digits",
                "split_file": SPLIT_FILE.name,
                "frozen_split_seed": split["seed"],
                "train_size": int(len(train_idx)),
                "val_size": int(len(val_idx)),
                "pipeline": "StandardScaler + SGDClassifier(loss=log_loss)",
                "epoch": epoch,
                "alpha": ALPHA,
                "learning_rate": "constant",
                "eta0": ETA0,
                "batch_size": batch_size,
                "seed": SEED,
                "primary_metric": PRIMARY_METRIC,
                "metric_meta": METRIC_META,
                "artifacts": {"skops": "model.skops"},
            }
            (epoch_dir / "model_config.json").write_text(
                json.dumps(epoch_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            report = classification_report(
                y_val, val_pred, target_names=[str(label) for label in range(10)], digits=4
            )
            (epoch_dir / "classification_report.txt").write_text(report, encoding="utf-8")
            snapshots[epoch] = epoch_dir
        print(
            f"epoch {epoch}/{epochs} | train_loss={row['train_loss']:.4f} "
            f"val_loss={row['val_loss']:.4f} train_accuracy={row['train_accuracy']:.4f} "
            f"val_accuracy={row['val_accuracy']:.4f} val_macro_f1={row['val_macro_f1']:.4f}"
        )

    final_dir = out_dir / f"epoch-{epochs:03d}"
    if final_dir.is_dir():
        shutil.copy2(final_dir / "model.skops", out_dir / "model.skops")
    info = {
        "epochs": epochs,
        "batch_size": batch_size,
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "upload_epochs": sorted(upload_epochs),
    }
    return history, snapshots, info


def main() -> None:
    args = build_parser().parse_args()
    use_temp = args.output_dir is None
    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(tempfile.mkdtemp(prefix="dshub-sklearn-digits-"))
    try:
        history, snapshots, info = train(out_dir, quick=args.quick)
        if args.dry_run:
            print(f"dry run: {len(snapshots)} snapshots written to {out_dir}")
            return

        run_metadata = {
            "example": EXAMPLE_ID,
            "dataset": "sklearn-digits",
            "seed": SEED,
            "primary_metric": PRIMARY_METRIC,
        }
        config = {
            "dataset": "sklearn.datasets.load_digits",
            "split": f"frozen stratified split in {SPLIT_FILE.name}",
            "split_file": SPLIT_FILE.name,
            "split_seed": SEED,
            "train_samples": info["train_size"],
            "val_samples": info["val_size"],
            "epochs": info["epochs"],
            "batch_size": info["batch_size"],
            "pipeline": "StandardScaler + SGDClassifier(loss=log_loss)",
            "alpha": ALPHA,
            "learning_rate": "constant",
            "eta0": ETA0,
            "upload_epochs": info["upload_epochs"],
            "primary_metric": PRIMARY_METRIC,
            "metric_meta": METRIC_META,
            "seed": SEED,
            "python": platform.python_version(),
        }
        with DualStateApi() as api:
            if args.run_id:
                run = api.get_training_run(args.run_id)
            else:
                run = api.create_training_run(
                    title=args.title,
                    mode=MODE,
                    framework=FRAMEWORK,
                    organization=args.organization,
                    metadata=run_metadata,
                )
            repo = args.repo or f"{run.namespace}/{DEFAULT_REPO}"
            with CheckpointReporter(
                api,
                run_id=run.id,
                repo=repo,
                framework=FRAMEWORK,
                mode=MODE,
                metadata=run_metadata,
                config=config,
                primary_metric=PRIMARY_METRIC,
                metric_meta=METRIC_META,
            ) as reporter:
                for row in history:
                    step = int(row["step"])
                    epoch = int(row["epoch"])
                    reporter.log(
                        {
                            "train_loss": row["train_loss"],
                            "val_loss": row["val_loss"],
                            "train_accuracy": row["train_accuracy"],
                            "val_accuracy": row["val_accuracy"],
                            "val_macro_f1": row["val_macro_f1"],
                        },
                        step=step,
                        epoch=epoch,
                    )
                    snapshot = snapshots.get(epoch)
                    if snapshot is not None:
                        upload = reporter.save(files=snapshot, step=step)
                        if upload is not None:
                            print(f"uploaded {upload.label} (step {step})")
            print(f"run: {run.id}")
            print(f"repo: {repo}")
    finally:
        if use_temp:
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
