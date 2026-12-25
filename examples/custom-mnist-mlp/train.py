#!/usr/bin/env python3
"""Train a small two-layer MLP on MNIST with NumPy and report it to the hub.

The canonical run uses only NumPy for the model, stdlib URL/gzip/struct parsing
for MNIST, and the official 60,000/10,000 train/test split. MNIST archives are
downloaded from a pinned HTTPS mirror with SHA-256 verification into the shared
`DSHUB_EXAMPLES_DATA` cache (default `~/.cache/dualstate-hub-examples/mnist`),
so the files are reused by the PyTorch example without depending on torchvision.
Snapshots are NumPy archives saved with `np.savez` at epochs 2, 5, 8 and 10.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import shutil
import struct
import tempfile
import urllib.request
from pathlib import Path

from dualstate_hub import DualStateApi
from dualstate_hub.training import CheckpointReporter

FRAMEWORK = "custom"
MODE = "local"
EXAMPLE_ID = "custom-mnist-mlp"
DEFAULT_TITLE = "Custom NumPy MNIST MLP (canonical example)"
DEFAULT_REPO = "example-custom-mnist-mlp"
PRIMARY_METRIC = "val_accuracy"

SEED = 42
EPOCHS = 10
BATCH_SIZE = 64
HIDDEN_UNITS = 256
LEARNING_RATE = 1e-3
UPLOAD_EPOCHS = (2, 5, 8, 10)
QUICK_EPOCHS = 2
QUICK_BATCH_SIZE = 8
QUICK_HIDDEN_UNITS = 16
QUICK_UPLOAD_EPOCHS = (1, 2)
DATA_DIR = Path(
    os.environ.get("DSHUB_EXAMPLES_DATA")
    or Path.home() / ".cache" / "dualstate-hub-examples" / "mnist"
)
RAW_DIR = DATA_DIR / "MNIST" / "raw"
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
SHA256_BY_FILE = {
    "train-images-idx3-ubyte": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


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


def ensure_idx_file(name: str, *, quick: bool = False) -> Path:
    """Return the uncompressed IDX file, downloading and verifying its gzip once."""
    raw_path = RAW_DIR / name
    if raw_path.is_file():
        return raw_path
    if quick:
        raise FileNotFoundError(
            f"--quick requires an existing IDX fixture at {raw_path}; "
            "place uncompressed MNIST files in DSHUB_EXAMPLES_DATA/MNIST/raw"
        )
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    gz_path = RAW_DIR / f"{name}.gz"
    if not gz_path.is_file():
        url = MIRROR + gz_path.name
        handle, temp_name = tempfile.mkstemp(dir=RAW_DIR, suffix=".part")
        temp_path = Path(temp_name)
        try:
            with (
                os.fdopen(handle, "wb") as target,
                urllib.request.urlopen(url, timeout=120) as response,
            ):
                shutil.copyfileobj(response, target)
            os.replace(temp_path, gz_path)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
    digest = hashlib.sha256(gz_path.read_bytes()).hexdigest()
    expected = SHA256_BY_FILE[name]
    if digest != expected:
        raise RuntimeError(f"SHA-256 mismatch for {gz_path}: expected {expected}, got {digest}")
    with gzip.open(gz_path, "rb") as source:
        raw_path.write_bytes(source.read())
    return raw_path


def read_idx_images(name: str, *, quick: bool = False):
    import numpy as np

    path = ensure_idx_file(name, quick=quick)
    data = path.read_bytes()
    if len(data) < 16:
        raise RuntimeError(f"{path} is too short for an IDX image file")
    magic, count, rows, cols = struct.unpack(">IIII", data[:16])
    if magic != 2051 or rows != 28 or cols != 28:
        raise RuntimeError(f"{path} has an unexpected IDX image header")
    pixels = np.frombuffer(data, dtype=np.uint8, offset=16)
    if pixels.size != count * rows * cols:
        raise RuntimeError(f"{path} pixel data does not match its header")
    return pixels.reshape(count, rows * cols).astype(np.float32) / 255.0


def read_idx_labels(name: str, *, quick: bool = False):
    import numpy as np

    path = ensure_idx_file(name, quick=quick)
    data = path.read_bytes()
    if len(data) < 8:
        raise RuntimeError(f"{path} is too short for an IDX label file")
    magic, count = struct.unpack(">II", data[:8])
    if magic != 2049:
        raise RuntimeError(f"{path} has an unexpected IDX label header")
    labels = np.frombuffer(data, dtype=np.uint8, offset=8)
    if labels.size != count:
        raise RuntimeError(f"{path} label data does not match its header")
    return labels.astype(np.int64)


def load_mnist(*, quick: bool = False):
    x_train = read_idx_images("train-images-idx3-ubyte", quick=quick)
    y_train = read_idx_labels("train-labels-idx1-ubyte", quick=quick)
    x_val = read_idx_images("t10k-images-idx3-ubyte", quick=quick)
    y_val = read_idx_labels("t10k-labels-idx1-ubyte", quick=quick)
    if len(x_train) != len(y_train) or len(x_val) != len(y_val):
        raise RuntimeError("MNIST image and label counts do not match")
    return x_train, y_train, x_val, y_val


class MLP:
    """Two-layer ReLU MLP (784 -> hidden -> 10) trained with Adam."""

    def __init__(self, input_size: int, hidden_size: int, num_classes: int, seed: int):
        import numpy as np

        rng = np.random.default_rng(seed)
        self.params = {
            "W1": (
                rng.standard_normal((input_size, hidden_size)) * np.sqrt(2.0 / input_size)
            ).astype(np.float32),
            "b1": np.zeros(hidden_size, dtype=np.float32),
            "W2": (
                rng.standard_normal((hidden_size, num_classes)) * np.sqrt(2.0 / hidden_size)
            ).astype(np.float32),
            "b2": np.zeros(num_classes, dtype=np.float32),
        }
        self.m = {name: np.zeros_like(value) for name, value in self.params.items()}
        self.v = {name: np.zeros_like(value) for name, value in self.params.items()}
        self.t = 0

    def forward(self, x):
        import numpy as np

        w1 = self.params["W1"]
        b1 = self.params["b1"]
        w2 = self.params["W2"]
        b2 = self.params["b2"]
        z1 = x @ w1 + b1
        hidden = np.maximum(z1, 0.0)
        logits = hidden @ w2 + b2
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)
        return probs, (x, z1, hidden)

    def predict_proba(self, x, *, batch_size: int = 1024):
        import numpy as np

        output = np.empty((len(x), self.params["b2"].shape[0]), dtype=np.float64)
        for start in range(0, len(x), batch_size):
            probs, _ = self.forward(x[start : start + batch_size])
            output[start : start + batch_size] = probs
        return output

    def step(self, x, y, learning_rate: float):
        import numpy as np

        probs, (inputs, z1, hidden) = self.forward(x)
        batch_size = len(y)
        rows = np.arange(batch_size)
        loss = float(-np.mean(np.log(np.clip(probs[rows, y], 1e-12, 1.0))))
        accuracy = float(np.mean(probs.argmax(axis=1) == y))
        dlogits = probs.copy()
        dlogits[rows, y] -= 1.0
        dlogits /= batch_size
        grads = {
            "W2": hidden.T @ dlogits,
            "b2": dlogits.sum(axis=0),
        }
        dhidden = dlogits @ self.params["W2"].T
        dz1 = dhidden * (z1 > 0)
        grads["W1"] = inputs.T @ dz1
        grads["b1"] = dz1.sum(axis=0)

        self.t += 1
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        for name, grad in grads.items():
            self.m[name] = beta1 * self.m[name] + (1.0 - beta1) * grad
            self.v[name] = beta2 * self.v[name] + (1.0 - beta2) * (grad * grad)
            m_hat = self.m[name] / (1.0 - beta1**self.t)
            v_hat = self.v[name] / (1.0 - beta2**self.t)
            update = learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
            self.params[name] -= update.astype(np.float32)
        return loss, accuracy


def evaluate(model: MLP, x, y, *, batch_size: int = 1024) -> tuple[float, float]:
    import numpy as np

    total_loss = 0.0
    correct = 0
    seen = 0
    for start in range(0, len(x), batch_size):
        stop = start + batch_size
        probs, _ = model.forward(x[start:stop])
        labels = y[start:stop]
        total_loss += float(
            -np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)))
        ) * len(labels)
        correct += int((probs.argmax(axis=1) == labels).sum())
        seen += len(labels)
    return total_loss / seen, correct / seen


def train(
    out_dir: Path, *, quick: bool
) -> tuple[list[dict[str, float | int]], dict[int, Path], dict[str, object]]:
    import numpy as np

    epochs = QUICK_EPOCHS if quick else EPOCHS
    batch_size = QUICK_BATCH_SIZE if quick else BATCH_SIZE
    hidden_units = QUICK_HIDDEN_UNITS if quick else HIDDEN_UNITS
    upload_epochs = set(QUICK_UPLOAD_EPOCHS if quick else UPLOAD_EPOCHS)

    x_train, y_train, x_val, y_val = load_mnist(quick=quick)
    model = MLP(x_train.shape[1], hidden_units, 10, SEED)
    rng = np.random.default_rng(SEED)

    history: list[dict[str, float | int]] = []
    snapshots: dict[int, Path] = {}
    global_step = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x_train))
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_seen = 0
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            loss, accuracy = model.step(x_train[batch], y_train[batch], LEARNING_RATE)
            epoch_loss += loss * len(batch)
            epoch_correct += int(round(accuracy * len(batch)))
            epoch_seen += len(batch)
            global_step += 1
        val_loss, val_accuracy = evaluate(model, x_val, y_val)
        row = {
            "step": global_step,
            "epoch": epoch,
            "train_loss": epoch_loss / epoch_seen,
            "val_loss": val_loss,
            "train_accuracy": epoch_correct / epoch_seen,
            "val_accuracy": val_accuracy,
        }
        history.append(row)
        if epoch in upload_epochs:
            epoch_dir = out_dir / f"epoch-{epoch:03d}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            model_path = epoch_dir / "model.npz"
            np.savez(model_path, **model.params)
            with np.load(model_path, allow_pickle=False) as loaded:
                if set(loaded.files) != set(model.params):
                    raise RuntimeError("model.npz is missing weight arrays")
                for name, value in model.params.items():
                    if loaded[name].shape != value.shape:
                        raise RuntimeError("model.npz weight shapes are inconsistent")
            epoch_config = {
                "dataset": "mnist",
                "split": "official MNIST train/test split (60000/10000)",
                "architecture": f"two-layer MLP 784 -> {hidden_units} -> 10 (ReLU, softmax)",
                "optimizer": "adam",
                "learning_rate": LEARNING_RATE,
                "batch_size": batch_size,
                "epoch": epoch,
                "seed": SEED,
                "primary_metric": PRIMARY_METRIC,
                "artifacts": {"checkpoint": "model.npz"},
            }
            (epoch_dir / "model_config.json").write_text(
                json.dumps(epoch_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            snapshots[epoch] = epoch_dir
        print(
            f"epoch {epoch}/{epochs} | train_loss={row['train_loss']:.4f} "
            f"val_loss={val_loss:.4f} train_accuracy={row['train_accuracy']:.4f} "
            f"val_accuracy={val_accuracy:.4f}"
        )

    final_dir = out_dir / f"epoch-{epochs:03d}"
    if final_dir.is_dir():
        shutil.copy2(final_dir / "model.npz", out_dir / "model.npz")
    info = {
        "epochs": epochs,
        "batch_size": batch_size,
        "hidden_units": hidden_units,
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "upload_epochs": sorted(upload_epochs),
        "numpy_version": np.__version__,
    }
    return history, snapshots, info


def main() -> None:
    args = build_parser().parse_args()
    use_temp = args.output_dir is None
    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(tempfile.mkdtemp(prefix="dshub-custom-mnist-mlp-"))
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
            "trainer": "numpy-mlp",
            "framework_version": info["numpy_version"],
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
            "numpy": info["numpy_version"],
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
            print(f"run: {run.id}")
            print(f"repo: {repo}")
    finally:
        if use_temp:
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
