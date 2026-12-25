"""Smoke tests for the runnable examples catalogue."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
EXAMPLE_SCRIPTS = {
    "pytorch-mnist": (
        "pytorch",
        EXAMPLES / "pytorch-mnist" / "train.py",
    ),
    "sklearn-digits": (
        "sklearn",
        EXAMPLES / "sklearn-digits" / "train.py",
    ),
    "custom-mnist-mlp": (
        "custom",
        EXAMPLES / "custom-mnist-mlp" / "train.py",
    ),
}
TRAIN_FIXTURE_COUNT = 32
VAL_FIXTURE_COUNT = 16


def _write_tiny_mnist_fixture(root: Path) -> Path:
    raw = root / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    def images(count: int) -> bytes:
        header = struct.pack(">IIII", 2051, count, 28, 28)
        pixels = bytearray()
        for index in range(count):
            label = index % 10
            for row in range(28):
                for col in range(28):
                    pixels.append(255 if (row * 28 + col) % 7 == label % 7 else 0)
        return header + bytes(pixels)

    def labels(count: int) -> bytes:
        return struct.pack(">II", 2049, count) + bytes(index % 10 for index in range(count))

    (raw / "train-images-idx3-ubyte").write_bytes(images(TRAIN_FIXTURE_COUNT))
    (raw / "train-labels-idx1-ubyte").write_bytes(labels(TRAIN_FIXTURE_COUNT))
    (raw / "t10k-images-idx3-ubyte").write_bytes(images(VAL_FIXTURE_COUNT))
    (raw / "t10k-labels-idx1-ubyte").write_bytes(labels(VAL_FIXTURE_COUNT))
    return root


def _base_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env.pop("DS_HUB_TOKEN", None)
    return env


def _run_help(script: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), "--help"],
        env=_base_env(),
        capture_output=True,
        text=True,
        check=False,
    )


def _run_quick_dry_run(
    name: str,
    group: str,
    script: Path,
    out_dir: Path,
    data_dir: Path,
) -> subprocess.CompletedProcess[str]:
    env = _base_env()
    env["DSHUB_EXAMPLES_DATA"] = str(data_dir)
    uv = shutil.which("uv") or "uv"
    return subprocess.run(
        [
            uv,
            "run",
            "--project",
            "examples",
            "--group",
            group,
            "python",
            str(script),
            "--quick",
            "--dry-run",
            "--output-dir",
            str(out_dir),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


def test_examples_catalogue_lists_every_example() -> None:
    catalogue = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    for name in EXAMPLE_SCRIPTS:
        assert name in catalogue
        directory = EXAMPLES / name
        assert (directory / "train.py").is_file()
        assert (directory / "README.md").is_file()
    for stale in ("sklearn-iris", "custom-linear-regression"):
        assert stale not in catalogue
    assert (EXAMPLES / "sklearn-digits" / "frozen_split.json").is_file()
    assert (EXAMPLES / "pyproject.toml").is_file()
    assert (EXAMPLES / "uv.lock").is_file()
    pyproject = (EXAMPLES / "pyproject.toml").read_text(encoding="utf-8")
    assert "custom = [" in pyproject
    assert "numpy==2.5.5" in pyproject


def test_frozen_split_integrity() -> None:
    split = json.loads(
        (EXAMPLES / "sklearn-digits" / "frozen_split.json").read_text(encoding="utf-8")
    )
    assert split["dataset"] == "sklearn.datasets.load_digits"
    assert split["seed"] == 42
    assert split["stratified"] is True
    train_indices = split["train_indices"]
    val_indices = split["val_indices"]
    assert len(train_indices) == split["train_size"] == 1437
    assert len(val_indices) == split["val_size"] == 360
    assert all(isinstance(index, int) for index in train_indices + val_indices)
    combined = train_indices + val_indices
    assert len(combined) == len(set(combined)) == 1797
    assert set(combined) == set(range(1797))
    assert not (set(train_indices) & set(val_indices))
    train_counts = split["train_class_counts"]
    val_counts = split["val_class_counts"]
    assert set(train_counts) == set(val_counts) == {str(label) for label in range(10)}
    assert sum(train_counts.values()) == split["train_size"]
    assert sum(val_counts.values()) == split["val_size"]
    for label in train_counts:
        assert train_counts[label] > 0
        assert val_counts[label] > 0


def test_cli_argument_parsing_without_ml_libraries() -> None:
    expected_options = (
        "--run-id",
        "--repo",
        "--organization",
        "--title",
        "--output-dir",
        "--quick",
        "--dry-run",
    )
    for name, (_, script) in EXAMPLE_SCRIPTS.items():
        result = _run_help(script)
        assert result.returncode == 0, (name, result.stderr)
        for option in expected_options:
            assert option in result.stdout, (name, option)


def test_quick_dry_runs_use_the_offline_fixture(tmp_path: Path) -> None:
    fixture = _write_tiny_mnist_fixture(tmp_path / "fixture")
    for name, (group, script) in EXAMPLE_SCRIPTS.items():
        out_dir = tmp_path / f"out-{name}"
        result = _run_quick_dry_run(name, group, script, out_dir, fixture)
        assert result.returncode == 0, (name, result.stderr)
        assert "dry run:" in result.stdout
        assert "epoch 1/" in result.stdout
        assert "val_accuracy=" in result.stdout
        assert (out_dir / "epoch-001").is_dir() or (out_dir / "epoch-001.pt").is_file()
    assert (tmp_path / "out-pytorch-mnist" / "epoch-001.pt").is_file()
    assert (tmp_path / "out-pytorch-mnist" / "epoch-002.pt").is_file()
    assert (tmp_path / "out-sklearn-digits" / "epoch-001" / "model.skops").is_file()
    assert (tmp_path / "out-sklearn-digits" / "epoch-001" / "classification_report.txt").is_file()
    custom_npz = tmp_path / "out-custom-mnist-mlp" / "epoch-001" / "model.npz"
    assert custom_npz.is_file()
    config = json.loads(
        (tmp_path / "out-custom-mnist-mlp" / "epoch-001" / "model_config.json").read_text(
            encoding="utf-8"
        )
    )
    assert config["primary_metric"] == "val_accuracy"
    # Quick mode never downloads or creates compressed MNIST archives.
    assert not list((fixture / "MNIST" / "raw").glob("*.gz"))


def test_custom_quick_fails_fast_without_fixture(tmp_path: Path) -> None:
    empty_data = tmp_path / "empty-data"
    result = _run_quick_dry_run(
        "custom-mnist-mlp",
        "custom",
        EXAMPLE_SCRIPTS["custom-mnist-mlp"][1],
        tmp_path / "out",
        empty_data,
    )
    assert result.returncode != 0
    assert "--quick requires an existing IDX fixture" in result.stderr
    assert not list(empty_data.rglob("*.gz"))
    assert not list(empty_data.rglob("*.part"))
