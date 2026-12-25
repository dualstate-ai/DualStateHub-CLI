#!/usr/bin/env python3
"""Train a pure-Python linear regression and report it to DualState Hub.

This example has no ML framework dependency: it generates a deterministic
synthetic dataset (y = 3x + 2 + noise), fits a line with full-batch gradient
descent, and pushes the learned parameters and metrics with CheckpointReporter.
It shows the "custom" framework path for any trainer or language.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import shutil
import tempfile
from pathlib import Path

from dualstate_hub import DualStateApi
from dualstate_hub.training import CheckpointReporter

FRAMEWORK = "custom"
MODE = "local"
EXAMPLE_ID = "custom-linear-regression"
DEFAULT_TITLE = "Custom linear regression (canonical example)"
DEFAULT_REPO = "example-custom-linear-regression"

SEED = 42
TRAIN_SAMPLES = 40
VAL_SAMPLES = 10
EPOCHS = 200
LEARNING_RATE = 0.05
SLOPE = 3.0
INTERCEPT = 2.0
NOISE_STD = 0.5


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
        help="Directory for the learned model JSON (default: a temporary directory).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Train and print metrics without contacting DualState Hub.",
    )
    return parser


def make_data() -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    rng = random.Random(SEED)

    def sample() -> tuple[float, float]:
        x = rng.uniform(-3.0, 3.0)
        y = SLOPE * x + INTERCEPT + rng.gauss(0.0, NOISE_STD)
        return x, y

    return (
        [sample() for _ in range(TRAIN_SAMPLES)],
        [sample() for _ in range(VAL_SAMPLES)],
    )


def mse(data: list[tuple[float, float]], slope: float, intercept: float) -> float:
    return sum((slope * x + intercept - y) ** 2 for x, y in data) / len(data)


def r2(data: list[tuple[float, float]], slope: float, intercept: float) -> float:
    mean_y = sum(y for _, y in data) / len(data)
    total = sum((y - mean_y) ** 2 for _, y in data)
    residual = sum((slope * x + intercept - y) ** 2 for x, y in data)
    return 1.0 - residual / total


def train() -> tuple[float, float, list[dict[str, float | int]], dict[str, float]]:
    train_data, val_data = make_data()
    slope = 0.0
    intercept = 0.0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, EPOCHS + 1):
        grad_slope = 0.0
        grad_intercept = 0.0
        for x, y in train_data:
            error = slope * x + intercept - y
            grad_slope += 2.0 * error * x / len(train_data)
            grad_intercept += 2.0 * error / len(train_data)
        slope -= LEARNING_RATE * grad_slope
        intercept -= LEARNING_RATE * grad_intercept
        history.append(
            {
                "step": epoch,
                "epoch": epoch,
                "train_mse": mse(train_data, slope, intercept),
                "val_mse": mse(val_data, slope, intercept),
                "val_r2": r2(val_data, slope, intercept),
            }
        )
    metrics = {
        "train_mse": float(history[-1]["train_mse"]),
        "val_mse": float(history[-1]["val_mse"]),
        "val_r2": float(history[-1]["val_r2"]),
    }
    return slope, intercept, history, metrics


def main() -> None:
    args = build_parser().parse_args()
    use_temp = args.output_dir is None
    out_dir = Path(tempfile.mkdtemp(prefix="dshub-custom-linear-"))
    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    try:
        slope, intercept, history, metrics = train()
        model_path = out_dir / "model.json"
        model_path.write_text(
            json.dumps({"slope": slope, "intercept": intercept}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"slope={slope:.4f} intercept={intercept:.4f}")
        for key, value in metrics.items():
            print(f"{key}={value:.4f}")
        if args.dry_run:
            print(f"dry run: model written to {model_path}")
            return

        run_metadata = {
            "example": EXAMPLE_ID,
            "dataset": "synthetic-linear-regression",
            "seed": SEED,
            "trainer": "pure-python-gradient-descent",
            "framework_version": "1.0.0",
        }
        config = {
            "dataset": "synthetic-linear-regression",
            "samples": TRAIN_SAMPLES + VAL_SAMPLES,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "slope": SLOPE,
            "intercept": INTERCEPT,
            "noise_std": NOISE_STD,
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
                artifacts={"checkpoint": model_path},
            ) as reporter:
                for row in history:
                    step = int(row["step"])
                    reporter.log(
                        {
                            "train_mse": row["train_mse"],
                            "val_mse": row["val_mse"],
                            "val_r2": row["val_r2"],
                        },
                        step=step,
                        epoch=int(row["epoch"]),
                    )
                upload = reporter.save(step=EPOCHS)
                if upload is not None:
                    print(f"uploaded {upload.label}")
            print(f"run: {run.id}")
            print(f"repo: {repo}")
    finally:
        if use_temp:
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
