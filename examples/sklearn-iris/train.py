#!/usr/bin/env python3
"""Fit a classic scikit-learn classifier on Iris and report the model to DualState Hub.

The example trains a StandardScaler + LogisticRegression pipeline on the built-in
Iris dataset (deterministic 80/20 stratified split) and uploads the fitted pipeline
in the portable skops format plus a JSON config and text report.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import tempfile
from pathlib import Path

import skops.io as sio
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dualstate_hub import DualStateApi
from dualstate_hub.training import CheckpointReporter

FRAMEWORK = "sklearn"
MODE = "local"
EXAMPLE_ID = "sklearn-iris"
DEFAULT_TITLE = "scikit-learn Iris logistic regression (canonical example)"
DEFAULT_REPO = "example-sklearn-iris"

SEED = 42
TEST_SIZE = 0.2
MAX_ITER = 1000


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
        help="Directory for the fitted model files (default: a temporary directory).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Train and print metrics without contacting DualState Hub.",
    )
    return parser


def train(out_dir: Path) -> dict[str, float]:
    iris = load_iris()
    x_train, x_val, y_train, y_val = train_test_split(
        iris.data,
        iris.target,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=iris.target,
    )
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=MAX_ITER, random_state=SEED),
    )
    classifier.fit(x_train, y_train)
    y_pred = classifier.predict(x_val)
    y_proba = classifier.predict_proba(x_val)
    metrics = {
        "train_accuracy": float(accuracy_score(y_train, classifier.predict(x_train))),
        "val_accuracy": float(accuracy_score(y_val, y_pred)),
        "val_macro_f1": float(f1_score(y_val, y_pred, average="macro")),
        "val_log_loss": float(log_loss(y_val, y_proba)),
    }

    sio.dump(classifier, out_dir / "model.skops")
    model_config = {
        "dataset": "iris",
        "features": list(iris.feature_names),
        "classes": [str(name) for name in iris.target_names],
        "pipeline": "StandardScaler + LogisticRegression",
        "max_iter": MAX_ITER,
        "seed": SEED,
        "test_size": TEST_SIZE,
        "artifacts": {"skops": "model.skops"},
    }
    (out_dir / "model_config.json").write_text(
        json.dumps(model_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = classification_report(y_val, y_pred, target_names=iris.target_names, digits=4)
    (out_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    return metrics


def main() -> None:
    args = build_parser().parse_args()
    use_temp = args.output_dir is None
    out_dir = Path(tempfile.mkdtemp(prefix="dshub-sklearn-iris-"))
    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    try:
        metrics = train(out_dir)
        for key, value in metrics.items():
            print(f"{key}={value:.4f}")
        if args.dry_run:
            print(f"dry run: artifacts written to {out_dir}")
            return

        run_metadata = {"example": EXAMPLE_ID, "dataset": "iris", "seed": SEED}
        config = {
            "dataset": "iris",
            "samples": 150,
            "test_size": TEST_SIZE,
            "pipeline": "StandardScaler + LogisticRegression",
            "max_iter": MAX_ITER,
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
            ) as reporter:
                reporter.log(metrics, step=1, epoch=1)
                upload = reporter.save(files=out_dir, step=1)
                if upload is not None:
                    print(f"uploaded {upload.label}")
            print(f"run: {run.id}")
            print(f"repo: {repo}")
    finally:
        if use_temp:
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
