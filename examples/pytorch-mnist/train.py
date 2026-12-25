#!/usr/bin/env python3
"""Train a small MLP on MNIST with plain PyTorch and report checkpoints to DualState Hub.

The example trains on the first 6000 MNIST training images and evaluates on the
first 1000 test images so it finishes in a few seconds on CPU. Training is
deterministic: fixed seed, one CPU thread, deterministic algorithms, and no
shuffling. Each epoch saves a snapshot and uploads it through CheckpointReporter.
"""

from __future__ import annotations

import argparse
import os
import platform
import random
import shutil
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from dualstate_hub import DualStateApi
from dualstate_hub.training import CheckpointReporter

FRAMEWORK = "pytorch"
MODE = "local"
EXAMPLE_ID = "pytorch-mnist"
DEFAULT_TITLE = "PyTorch MNIST MLP (canonical example)"
DEFAULT_REPO = "example-pytorch-mnist"

SEED = 42
TRAIN_SAMPLES = 6000
VAL_SAMPLES = 1000
EPOCHS = 2
BATCH_SIZE = 64
HIDDEN_UNITS = 128
LEARNING_RATE = 1e-3
DATA_DIR = Path(
    os.environ.get("DSHUB_EXAMPLES_DATA")
    or Path.home() / ".cache" / "dualstate-hub-examples" / "mnist"
)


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
        "--dry-run",
        action="store_true",
        help="Train and print metrics without contacting DualState Hub.",
    )
    return parser


def seed_everything() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def load_data() -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    train_full = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    val_full = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
    train_loader = DataLoader(
        Subset(train_full, range(TRAIN_SAMPLES)), batch_size=BATCH_SIZE, shuffle=False
    )
    val_loader = DataLoader(Subset(val_full, range(VAL_SAMPLES)), batch_size=256, shuffle=False)
    return train_loader, val_loader


def build_model() -> nn.Module:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, HIDDEN_UNITS),
        nn.ReLU(),
        nn.Linear(HIDDEN_UNITS, 10),
    )


def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    seen = 0
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            total_loss += float(loss_fn(logits, labels).item()) * len(labels)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            seen += len(labels)
    return total_loss / seen, correct / seen


def train(out_dir: Path) -> tuple[list[dict[str, float | int]], dict[int, Path]]:
    seed_everything()
    train_loader, val_loader = load_data()
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    history: list[dict[str, float | int]] = []
    snapshots: dict[int, Path] = {}
    global_step = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
            seen += len(labels)
            global_step += 1
        val_loss, val_accuracy = evaluate(model, val_loader, loss_fn)
        snapshot = out_dir / f"epoch-{epoch:03d}.pt"
        torch.save(model.state_dict(), snapshot)
        row = {
            "step": global_step,
            "epoch": epoch,
            "train_loss": total_loss / seen,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }
        history.append(row)
        snapshots[global_step] = snapshot
        print(
            f"epoch {epoch}/{EPOCHS} | train_loss={row['train_loss']:.4f} "
            f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}"
        )
    return history, snapshots


def main() -> None:
    args = build_parser().parse_args()
    use_temp = args.output_dir is None
    out_dir = Path(tempfile.mkdtemp(prefix="dshub-pytorch-mnist-"))
    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    try:
        history, snapshots = train(out_dir)
        if args.dry_run:
            print(f"dry run: {len(snapshots)} snapshots written to {out_dir}")
            return

        run_metadata = {"example": EXAMPLE_ID, "dataset": "mnist", "seed": SEED}
        config = {
            "dataset": "mnist",
            "train_samples": TRAIN_SAMPLES,
            "val_samples": VAL_SAMPLES,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "hidden_units": HIDDEN_UNITS,
            "optimizer": "adam",
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "threads": 1,
            "device": "cpu",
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
                for row in history:
                    step = int(row["step"])
                    reporter.log(
                        {
                            "train_loss": row["train_loss"],
                            "val_loss": row["val_loss"],
                            "val_accuracy": row["val_accuracy"],
                        },
                        step=step,
                        epoch=int(row["epoch"]),
                    )
                    upload = reporter.save(files=snapshots[step], step=step)
                    if upload is not None:
                        print(f"uploaded {upload.label} (step {step})")
            print(f"run: {run.id}")
            print(f"repo: {repo}")
    finally:
        if use_temp:
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
