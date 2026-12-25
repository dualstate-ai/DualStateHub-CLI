"""Smoke tests for the runnable examples catalogue."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
CUSTOM_SCRIPT = EXAMPLES / "custom-linear-regression" / "train.py"


def _run_custom_dry_run(out_dir: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env.pop("DS_HUB_TOKEN", None)
    return subprocess.run(
        [
            sys.executable,
            str(CUSTOM_SCRIPT),
            "--dry-run",
            "--output-dir",
            str(out_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_examples_catalogue_lists_every_example() -> None:
    catalogue = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    for name in ("pytorch-mnist", "sklearn-iris", "custom-linear-regression"):
        assert name in catalogue
        directory = EXAMPLES / name
        assert (directory / "train.py").is_file()
        assert (directory / "README.md").is_file()
    assert (EXAMPLES / "pyproject.toml").is_file()
    assert (EXAMPLES / "uv.lock").is_file()


def test_custom_example_dry_run_is_reproducible(tmp_path: Path) -> None:
    first = _run_custom_dry_run(tmp_path / "first")
    second = _run_custom_dry_run(tmp_path / "second")
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    reference = (
        "slope=2.9685 intercept=1.9055",
        "train_mse=0.1741",
        "val_mse=0.5472",
        "val_r2=0.9734",
    )
    first_lines = [line for line in first.stdout.splitlines() if not line.startswith("dry run:")]
    second_lines = [line for line in second.stdout.splitlines() if not line.startswith("dry run:")]
    assert first_lines == list(reference)
    assert second_lines == list(reference)

    first_model = (tmp_path / "first" / "model.json").read_bytes()
    second_model = (tmp_path / "second" / "model.json").read_bytes()
    assert first_model == second_model
    model = json.loads(first_model)
    assert set(model) == {"slope", "intercept"}
    assert abs(model["slope"] - 2.9685) < 0.001
    assert abs(model["intercept"] - 1.9055) < 0.001
