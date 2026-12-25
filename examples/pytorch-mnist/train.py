#!/usr/bin/env python3
"""Train a two-layer MLP on full MNIST with PyTorch and report checkpoints to the hub.

The canonical run trains a 512-unit MLP on the official 60,000-image MNIST
training split and evaluates on the official 10,000-image test split. Training
is deterministic: fixed seed, one CPU thread, deterministic algorithms, and no
shuffling. Each epoch logs train_loss, val_loss, train_accuracy and
val_accuracy; snapshots are saved and uploaded at epochs 2, 5 and 10.
"""

from __future__ import annotations

import argparse
import os
import platform
import random
import shutil
import tempfile
from pathlib import Path

from dualstate_hub import DualStateApi
from dualstate_hub.training import CheckpointReporter

FRAMEWORK = "pytorch"
MODE = "local"
EXAMPLE_ID = "pytorch-mnist"
DEFAULT_TITLE = "PyTorch MNIST MLP (canonical example)"
DEFAULT_REPO = "example-pytorch-mnist"
PRIMARY_METRIC = "val_accuracy"

SEED = 42
EPOCHS = 10
BATCH_SIZE = 128
HIDDEN_UNITS = 512
LEARNING_RATE = 1e-3
UPLOAD_EPOCHS = (2, 5, 10)
QUICK_EPOCHS = 2
QUICK_BATCH_SIZE = 8
QUICK_HIDDEN_UNITS = 16
QUICK_UPLOAD_EPOCHS = (1, 2)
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
        "--quick",
        action="store_true",
        help="Use a tiny local IDX fixture and a short run for smoke tests.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Train and print metrics without contacting DualState Hub.",
    )
    return parser


def _load_torch():
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    return torch, nn, DataLoader, datasets, transforms


def seed_everything(torch) -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def load_data(torch, DataLoader, datasets, transforms, *, batch_size: int, quick: bool):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    train_full = datasets.MNIST(DATA_DIR, train=True, download=not quick, transform=transform)
    val_full = datasets.MNIST(DATA_DIR, train=False, download=not quick, transform=transform)
    train_loader = DataLoader(train_full, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_full, batch_size=512, shuffle=False, num_workers=0)
    return train_loader, val_loader, len(train_full), len(val_full)


def build_model(nn, hidden_units: int):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, hidden_units),
        nn.ReLU(),
        nn.Linear(hidden_units, 10),
    )


def evaluate(torch, model, loader, loss_fn):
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


def train(
    out_dir: Path, *, quick: bool
) -> tuple[list[dict[str, float | int]], dict[int, Path], dict[str, object]]:
    torch, nn, DataLoader, datasets, transforms = _load_torch()
    epochs = QUICK_EPOCHS if quick else EPOCHS
    batch_size = QUICK_BATCH_SIZE if quick else BATCH_SIZE
    hidden_units = QUICK_HIDDEN_UNITS if quick else HIDDEN_UNITS
    upload_epochs = set(QUICK_UPLOAD_EPOCHS if quick else UPLOAD_EPOCHS)

    seed_everything(torch)
    train_loader, val_loader, train_samples, val_samples = load_data(
        torch,
        DataLoader,
        datasets,
        transforms,
        batch_size=batch_size,
        quick=quick,
    )
    model = build_model(nn, hidden_units)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    history: list[dict[str, float | int]] = []
    snapshots: dict[int, Path] = {}
    global_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        seen = 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            seen += len(labels)
            global_step += 1
        val_loss, val_accuracy = evaluate(torch, model, val_loader, loss_fn)
        row = {
            "step": global_step,
            "epoch": epoch,
            "train_loss": total_loss / seen,
            "val_loss": val_loss,
            "train_accuracy": correct / seen,
            "val_accuracy": val_accuracy,
        }
        history.append(row)
        if epoch in upload_epochs:
            snapshot = out_dir / f"epoch-{epoch:03d}.pt"
            torch.save(model.state_dict(), snapshot)
            snapshots[epoch] = snapshot
        print(
            f"epoch {epoch}/{epochs} | train_loss={row['train_loss']:.4f} "
            f"val_loss={val_loss:.4f} train_accuracy={row['train_accuracy']:.4f} "
            f"val_accuracy={val_accuracy:.4f}"
        )
    info = {
        "epochs": epochs,
        "batch_size": batch_size,
        "hidden_units": hidden_units,
        "train_samples": train_samples,
        "val_samples": val_samples,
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
        out_dir = Path(tempfile.mkdtemp(prefix="dshub-pytorch-mnist-"))
    try:
        history, snapshots, info = train(out_dir, quick=args.quick)
        if args.dry_run:
            print(f"dry run: {len(snapshots)} snapshots written to {out_dir}")
            return

        run_metadata = {
            "example": EXAMPLE_ID,
            "dataset": "mnist",
            "seed": SEED,
            "primary_metric": PRIMARY_METRIC,
        }
        config = {
            "dataset": "mnist",
            "split": "official MNIST train/test split (60000/10000)",
            "train_samples": info["train_samples"],
            "val_samples": info["val_samples"],
            "epochs": info["epochs"],
            "batch_size": info["batch_size"],
            "hidden_units": info["hidden_units"],
            "optimizer": "adam",
            "learning_rate": LEARNING_RATE,
            "upload_epochs": info["upload_epochs"],
            "primary_metric": PRIMARY_METRIC,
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
                primary_metric=PRIMARY_METRIC,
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
                        },
                        step=step,
                        epoch=epoch,
                    )
                    snapshot = snapshots.get(epoch)
                    if snapshot is not None:
                        upload = reporter.save(files=snapshot, step=step)
                        if upload is not None:
                            print(f"uploaded {upload.label} (step {step})")
                    elif step == int(history[-1]["step"]):
                        upload = reporter.save(step=step)
                        if upload is not None:
                            print(f"uploaded {upload.label} (step {step})")
            print(f"run: {run.id}")
            print(f"repo: {repo}")
    finally:
        if use_temp:
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
