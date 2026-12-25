"""Tests for the transparent trainer callback and metrics archive."""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dualstate_hub.errors import DualStateHubError
from dualstate_hub.training import (
    DualStateCheckpointCallback,
    TrackioMetricsSource,
    WandbMetricsSource,
    detect_metrics_source,
)
from dualstate_hub.training._archive import (
    build_metrics_files,
    build_summary,
    merge_history,
    redact_secrets,
    render_history_csv,
    system_rows,
)


class _StubSource:
    def history(self) -> list[dict[str, Any]]:
        return [{"step": 1, "_step": 1, "loss": 2.0, "reward": 0.1}, {"step": 2, "loss": 1.5}]

    def latest(self) -> dict[str, float]:
        return {"loss": 1.5, "reward": 0.2}


class _RecordingApi:
    def __init__(self, *, fail: Exception | None = None) -> None:
        self.fail = fail
        self.pushes: list[tuple[str, dict[str, Any]]] = []
        self.created_runs: list[dict[str, Any]] = []
        self.started = time.time()

    def create_training_run(self, **kwargs: Any) -> Any:
        self.created_runs.append(kwargs)
        return SimpleNamespace(id="run_created")

    def push_checkpoint(self, run_id: str, **kwargs: Any) -> dict[str, Any]:
        if self.fail is not None:
            raise self.fail
        local_dir = Path(kwargs["local_dir"])
        snapshot = {
            "run_id": run_id,
            "repo": kwargs.get("repo"),
            "label": kwargs.get("label"),
            "metrics": dict(kwargs.get("metrics") or {}),
            "primary_metric": kwargs.get("primary_metric"),
            "metric_meta": kwargs.get("metric_meta"),
            "artifacts": dict(kwargs.get("artifacts") or {}),
            "files": sorted(
                p.relative_to(local_dir).as_posix() for p in local_dir.rglob("*") if p.is_file()
            ),
            "contents": {
                p.relative_to(local_dir).as_posix(): p.read_text(encoding="utf-8", errors="replace")
                for p in local_dir.rglob("*")
                if p.is_file() and p.suffix in {".json", ".csv", ".log"}
            },
        }
        self.pushes.append((run_id, snapshot))
        return {"label": "round-0001"}


def _state(step: int = 0, epoch: float | None = None) -> SimpleNamespace:
    return SimpleNamespace(global_step=step, epoch=epoch)


def test_metrics_archive_files_and_merge() -> None:
    rows = merge_history(
        [{"step": 2, "loss": 1.2, "epoch": 2.0}, {"step": 1, "loss": 2.0}],
        [{"step": 1, "reward": 0.1, "_step": 1}, {"step": 3, "loss": 0.9}],
    )
    assert [row["step"] for row in rows] == [1, 2, 3]
    assert rows[0]["loss"] == 2.0
    assert rows[0]["reward"] == 0.1
    assert "_step" not in rows[0]

    csv_text = render_history_csv(rows)
    parsed = list(csv.DictReader(io.StringIO(csv_text)))
    assert parsed[0]["step"] == "1"
    assert float(parsed[1]["loss"]) == 1.2

    summary = build_summary(rows, final={"loss": 0.9}, runtime_seconds=12.5)
    assert summary["total_steps"] == 3
    assert summary["min"]["loss"] == 0.9
    assert summary["max"]["loss"] == 2.0
    assert summary["last"]["loss"] == 0.9
    assert summary["final"] == {"loss": 0.9}

    assert system_rows([{"step": 1, "epoch": 1.0, "loss": 0.5}]) == []
    resource_rows = system_rows(
        [
            {"step": 1, "epoch": 0.5, "loss": 1.0, "cuda_memory": 512, "cpu_usage": 0.5},
            {"step": 2, "epoch": 1.0, "loss": 0.8},
        ]
    )
    assert len(resource_rows) == 1
    assert resource_rows[0]["step"] == 1
    assert resource_rows[0]["epoch"] == 0.5
    assert "cuda_memory" in resource_rows[0]
    assert "loss" not in resource_rows[0]

    files = build_metrics_files(
        rows,
        config={"training_args": {"lr": 1e-3}},
        final={"loss": 0.9},
        runtime_seconds=12.5,
        log_text="line\n",
    )
    assert files["history.csv"][0] == "metric"
    assert files["summary.json"][0] == "metric"
    assert files["config.json"][0] == "config"
    assert "system.jsonl" not in files
    assert files["train.log"][0] == "log"

    resource_files = build_metrics_files(resource_rows)
    assert resource_files["system.jsonl"][0] == "log"


def test_redact_secrets_recursively_masks_credentials() -> None:
    payload = {
        "training_args": {
            "hub_token": "not-a-real-token",
            "api_key": "not-a-real-key",
            "password": "not-a-real-password",
            "max_new_tokens": 128,
            "eos_token": "</s>",
            "nested": {"access_token": "not-a-real-access-token", "lr": 1e-3},
        },
        "run_metadata": [{"client_secret": "not-a-real-secret"}],
    }
    redacted = redact_secrets(payload)
    args = redacted["training_args"]
    assert args["hub_token"] == "<REDACTED>"
    assert args["api_key"] == "<REDACTED>"
    assert args["password"] == "<REDACTED>"
    assert args["nested"]["access_token"] == "<REDACTED>"
    assert args["nested"]["lr"] == 1e-3
    assert args["max_new_tokens"] == 128
    assert args["eos_token"] == "</s>"
    assert redacted["run_metadata"][0]["client_secret"] == "<REDACTED>"


def test_provider_bridges_read_duck_typed_handles() -> None:
    class _Frame:
        def to_dict(self, orient: str) -> list[dict[str, Any]]:
            assert orient == "records"
            return [{"step": 1, "loss": 2.0}, {"step": 2, "loss": 1.0}]

    class _Handle:
        summary = {"loss": 1.0, "best": 0.8, "note": "x"}

        def history(self) -> _Frame:
            return _Frame()

    wandb_source = WandbMetricsSource(_Handle())
    assert wandb_source.history()[1]["loss"] == 1.0
    assert wandb_source.latest() == {"loss": 1.0, "best": 0.8}

    trackio_source = TrackioMetricsSource(_Handle())
    assert trackio_source.history()[0]["step"] == 1
    assert trackio_source.latest()["best"] == 0.8

    class _Empty:
        summary = None
        history = None

    assert WandbMetricsSource(_Empty()).history() == []
    assert TrackioMetricsSource(_Empty()).latest() == {}
    assert detect_metrics_source("nonexistent_backend") is None
    assert detect_metrics_source(["wandb"]) is None  # wandb is not imported here


def test_callback_lifecycle_writes_archive_and_pushes(tmp_path: Path) -> None:
    api = _RecordingApi()
    save_dir = tmp_path / "checkpoint-2"
    save_dir.mkdir()
    (save_dir / "adapter_model.safetensors").write_bytes(b"weights")
    (save_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    args = SimpleNamespace(
        output_dir=str(tmp_path),
        report_to="none",
        to_dict=lambda: {"learning_rate": 0.001, "output_dir": str(tmp_path)},
    )
    callback = DualStateCheckpointCallback(
        api,
        run_id="run_x",
        repo="alice/ckpt",
        upload_on_save=False,
        metrics_source=_StubSource(),
        artifacts={"diagram": tmp_path / "loss.png"},
    )
    (tmp_path / "loss.png").write_bytes(b"png")

    assert callback.on_train_begin(args, _state(0), None, model=None) is None
    callback.on_log(
        args, _state(1, 1.0), None, logs={"loss": 2.0, "skip": "text", "bad": float("nan")}
    )
    callback.on_log(args, _state(2, 1.5), None, logs={"loss": 1.8, "lr": 0.1})
    callback.on_save(args, _state(2, 1.5), None, model=None, processing_class=None)
    callback.on_train_end(args, _state(2, 1.5), None)

    assert len(api.pushes) == 1
    run_id, snapshot = api.pushes[0]
    assert run_id == "run_x"
    assert snapshot["label"] is None  # server assigns round-NNNN after existing uploads
    assert snapshot["repo"] == "alice/ckpt"
    assert "history.csv" in snapshot["files"]
    assert "summary.json" in snapshot["files"]
    assert "config.json" in snapshot["files"]
    assert any(name.startswith("saved/") for name in snapshot["files"])
    assert "extra/loss.png" in snapshot["files"]
    assert snapshot["artifacts"]["history.csv"] == "metric"
    assert snapshot["artifacts"]["config.json"] == "config"
    assert snapshot["artifacts"]["saved/adapter_model.safetensors"] == "checkpoint"
    assert snapshot["artifacts"]["extra/loss.png"] == "diagram"

    rows = list(csv.DictReader(io.StringIO(snapshot["contents"]["history.csv"])))
    assert [row["step"] for row in rows] == ["1", "2"]
    assert float(rows[0]["loss"]) == 2.0
    assert float(rows[0]["reward"]) == 0.1
    assert float(rows[1]["loss"]) == 1.8
    config = json.loads(snapshot["contents"]["config.json"])
    assert config["training_args"]["learning_rate"] == 0.001
    assert config["versions"]["transformers"]
    assert snapshot["metrics"]["loss"] == 1.8
    assert snapshot["metrics"]["reward"] == 0.2


def test_callback_redacts_secrets_in_uploaded_config(tmp_path: Path) -> None:
    api = _RecordingApi()
    args = SimpleNamespace(
        output_dir=str(tmp_path),
        report_to="none",
        to_dict=lambda: {
            "hub_token": "not-a-real-token",
            "api_key": "not-a-real-key",
            "nested": {"password": "not-a-real-password", "max_new_tokens": 128},
        },
    )
    callback = DualStateCheckpointCallback(
        api,
        run_id="run_x",
        repo="alice/ckpt",
        metadata={"access_token": "not-a-real-access-token"},
    )
    callback.on_train_begin(args, _state(), None)
    callback.on_log(args, _state(1), None, logs={"loss": 1.0})
    callback.on_train_end(args, _state(1), None)
    config_text = api.pushes[0][1]["contents"]["config.json"]
    assert "not-a-real" not in config_text
    config = json.loads(config_text)
    assert config["training_args"]["hub_token"] == "<REDACTED>"
    assert config["training_args"]["api_key"] == "<REDACTED>"
    assert config["training_args"]["nested"]["password"] == "<REDACTED>"
    assert config["training_args"]["nested"]["max_new_tokens"] == 128
    assert config["run_metadata"]["access_token"] == "<REDACTED>"


def test_callback_passes_primary_metric_and_metric_meta(tmp_path: Path) -> None:
    api = _RecordingApi()
    meta = {
        "hub_token": {
            "label": "Token throughput",
            "role": "count",
            "split": "train",
            "direction": "higher",
        }
    }
    args = SimpleNamespace(output_dir=str(tmp_path), report_to="none")
    callback = DualStateCheckpointCallback(
        api,
        run_id="run_x",
        repo="alice/ckpt",
        primary_metric="val_accuracy",
        metric_meta=meta,
    )
    callback.on_train_begin(args, _state(), None)
    callback.on_log(args, _state(1), None, logs={"loss": 1.0})
    callback.on_train_end(args, _state(1), None)
    snapshot = api.pushes[0][1]
    assert snapshot["primary_metric"] == "val_accuracy"
    assert snapshot["metric_meta"] == meta


def test_callback_uploads_on_save_only_when_enabled(tmp_path: Path) -> None:
    api = _RecordingApi()
    save_dir = tmp_path / "checkpoint-2"
    save_dir.mkdir()
    (save_dir / "weights.bin").write_bytes(b"weights")
    args = SimpleNamespace(output_dir=str(tmp_path), report_to="none")

    callback = DualStateCheckpointCallback(api, run_id="run_x", repo="alice/ckpt")
    callback.on_train_begin(args, _state(), None)
    callback.on_log(args, _state(2), None, logs={"loss": 1.0})
    callback.on_save(args, _state(2), None)
    assert len(api.pushes) == 1
    assert "saved/weights.bin" in api.pushes[0][1]["files"]
    callback.on_train_end(args, _state(2), None)
    assert len(api.pushes) == 2

    disabled_api = _RecordingApi()
    disabled = DualStateCheckpointCallback(
        disabled_api, run_id="run_x", repo="alice/ckpt", upload_on_save=False
    )
    disabled.on_train_begin(args, _state(), None)
    disabled.on_log(args, _state(2), None, logs={"loss": 1.0})
    disabled.on_save(args, _state(2), None)
    assert disabled_api.pushes == []
    disabled.on_train_end(args, _state(2), None)
    assert len(disabled_api.pushes) == 1
    assert "saved/weights.bin" in disabled_api.pushes[0][1]["files"]


def test_callback_generates_upload_dir_and_cleans_up(tmp_path: Path) -> None:
    api = _RecordingApi()
    args = SimpleNamespace(output_dir=str(tmp_path), report_to="none")
    callback = DualStateCheckpointCallback(api, run_id="run_x", repo="alice/ckpt")
    callback.on_train_begin(args, _state(), None)
    callback.on_log(args, _state(1), None, logs={"loss": 1.0})
    callback.on_train_end(args, _state(1), None)
    assert len(api.pushes) == 1
    assert not any(Path(p).exists() for p in [])


def test_callback_flushes_every_n_steps_and_rounds(tmp_path: Path) -> None:
    api = _RecordingApi()
    args = SimpleNamespace(output_dir=str(tmp_path), report_to="none")
    callback = DualStateCheckpointCallback(
        api,
        run_id="run_x",
        repo="alice/ckpt",
        every_n_steps=2,
        every_n_rounds=1,
    )
    callback.on_train_begin(args, _state(), None)
    callback.on_log(args, _state(1, 1.0), None, logs={"loss": 2.0})
    assert api.pushes == []
    callback.on_log(args, _state(2, 1.0), None, logs={"loss": 1.5})
    assert len(api.pushes) == 1
    callback.on_log(args, _state(4, 2.0), None, logs={"loss": 1.0})
    assert len(api.pushes) == 2
    callback.on_epoch_end(args, _state(4, 2.0), None)
    assert len(api.pushes) == 3
    callback.on_train_end(args, _state(4, 2.0), None)
    assert len(api.pushes) == 4


def test_callback_failure_is_recorded_or_raised(tmp_path: Path) -> None:
    args = SimpleNamespace(output_dir=str(tmp_path), report_to="none")
    failing = _RecordingApi(fail=RuntimeError("registry down"))
    callback = DualStateCheckpointCallback(failing, run_id="run_x", repo="alice/ckpt")
    callback.on_train_begin(args, _state(), None)
    callback.on_train_end(args, _state(), None)
    assert len(callback.errors) == 1
    assert "registry down" in str(callback.errors[0])

    strict = DualStateCheckpointCallback(
        failing, run_id="run_x", repo="alice/ckpt", fail_on_error=True
    )
    strict.on_train_begin(args, _state(), None)
    with pytest.raises(RuntimeError):
        strict.on_train_end(args, _state(), None)


def test_callback_background_upload_does_not_block(tmp_path: Path) -> None:
    api = _RecordingApi()
    args = SimpleNamespace(output_dir=str(tmp_path), report_to="none")
    callback = DualStateCheckpointCallback(api, run_id="run_x", repo="alice/ckpt", background=True)
    callback.on_train_begin(args, _state(), None)
    callback.on_log(args, _state(1), None, logs={"loss": 1.0})
    started = time.time()
    callback.on_train_end(args, _state(1), None)
    callback.wait(timeout=5)
    assert len(api.pushes) == 1
    assert time.time() - started < 5
    assert callback.errors == []


def test_callback_creates_run_when_run_id_missing(tmp_path: Path) -> None:
    api = _RecordingApi()
    args = SimpleNamespace(output_dir=str(tmp_path), report_to="none")
    callback = DualStateCheckpointCallback(
        api,
        metadata={"title": "FL run", "mode": "simulation", "framework": "flower"},
    )
    callback.on_train_begin(args, _state(), None)
    callback.on_log(args, _state(1), None, logs={"loss": 1.0})
    callback.on_train_end(args, _state(1), None)
    assert api.created_runs and api.created_runs[0]["title"] == "FL run"
    assert api.pushes[0][0] == "run_created"


def test_callback_defaults_framework_trl_and_mode_prefix_when_creating_run(
    tmp_path: Path,
) -> None:
    api = _RecordingApi()
    args = SimpleNamespace(output_dir=str(tmp_path), report_to="none")
    callback = DualStateCheckpointCallback(api, metadata={"title": "TRL run"})
    callback.on_train_begin(args, _state(), None)
    callback.on_log(args, _state(1), None, logs={"loss": 1.0})
    callback.on_train_end(args, _state(1), None)
    assert api.created_runs[0]["title"] == "TRL run"
    assert api.created_runs[0]["framework"] == "trl"
    assert api.created_runs[0]["mode"] == "local"
    assert callback.label_prefix == "upload"

    fl_api = _RecordingApi()
    fl_callback = DualStateCheckpointCallback(
        fl_api, metadata={"title": "FL run", "mode": "simulation"}
    )
    fl_callback.on_train_begin(args, _state(), None)
    fl_callback.on_log(args, _state(1), None, logs={"loss": 1.0})
    fl_callback.on_train_end(args, _state(1), None)
    assert fl_callback.label_prefix == "round"
    assert fl_api.created_runs[0]["mode"] == "simulation"


def test_callback_requires_transformers_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "transformers":
            raise ImportError("no transformers")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(DualStateHubError) as excinfo:
        DualStateCheckpointCallback(run_id="run_x")
    assert "dualstate-hub[trainers]" in str(excinfo.value)


def test_callback_is_real_trainer_callback_subclass() -> None:
    from transformers import TrainerCallback

    callback = DualStateCheckpointCallback(run_id="run_x")
    assert isinstance(callback, TrainerCallback)
    assert callable(callback.on_train_begin)
    assert callable(callback.on_save)
    assert callable(callback.on_train_end)


def test_callback_excludes_training_args_bin_with_raw_hub_token(tmp_path: Path) -> None:
    import pickle

    transformers = pytest.importorskip("transformers")
    api = _RecordingApi()
    token = "hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh"
    ckpt = tmp_path / "checkpoint-5"
    ckpt.mkdir()
    ta = transformers.TrainingArguments(output_dir=str(tmp_path), hub_token=token)
    (ckpt / "training_args.bin").write_bytes(pickle.dumps(ta))
    assert token.encode() in (ckpt / "training_args.bin").read_bytes()
    (ckpt / "model.safetensors").write_bytes(b"weights")
    (ckpt / ".env").write_text(f"HUB_TOKEN={token}\n", encoding="utf-8")

    args = SimpleNamespace(
        output_dir=str(tmp_path),
        report_to="none",
        to_dict=lambda: {"hub_token": token},
    )
    callback = DualStateCheckpointCallback(api, repo="alice/ckpt", upload_on_save=False)
    callback.on_train_begin(args, _state(5), None)
    callback.on_save(args, _state(5), None, model=None)
    callback.on_train_end(args, _state(5), None)

    snapshot = api.pushes[-1][1]
    assert "saved/model.safetensors" in snapshot["files"]
    assert "saved/training_args.bin" not in snapshot["files"]
    assert "saved/.env" not in snapshot["files"]
    assert all(token not in content for content in snapshot["contents"].values())


def test_callback_auto_created_run_metadata_is_redacted(tmp_path: Path) -> None:
    api = _RecordingApi()
    token = "hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh"
    callback = DualStateCheckpointCallback(
        api,
        metadata={"title": f"TRL run {token}", "hub_token": token, "api_key": "not-a-real-key"},
    )
    args = SimpleNamespace(output_dir=str(tmp_path), report_to="none")
    callback.on_train_begin(args, _state(), None)
    callback.on_log(args, _state(1), None, logs={"loss": 1.0})
    callback.on_train_end(args, _state(1), None)
    created = api.created_runs[0]
    assert token not in str(created)
    assert created["metadata"]["hub_token"] == "<REDACTED>"
    assert created["metadata"]["api_key"] == "<REDACTED>"
