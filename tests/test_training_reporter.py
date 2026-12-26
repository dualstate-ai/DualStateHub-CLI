"""Tests for the transformer-free CheckpointReporter."""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dualstate_hub import CheckpointManifestError
from dualstate_hub.training import CheckpointReporter
from dualstate_hub.training._archive import build_node_metrics_files


class _FakeApi:
    def __init__(
        self,
        *,
        fail: Exception | None = None,
        delay: float = 0.0,
        summary: dict[str, Any] | None = None,
    ) -> None:
        self.fail = fail
        self.delay = delay
        self.summary = summary
        self.pushes: list[tuple[str, dict[str, Any]]] = []
        self.created_runs: list[dict[str, Any]] = []

    def create_training_run(self, **kwargs: Any) -> Any:
        self.created_runs.append(kwargs)
        return SimpleNamespace(id="run_created")

    def _resolve_checkpoint_repo(
        self, repo: str | None, *, namespace: str | None, run_id: str
    ) -> str:
        return repo or "alice/default"

    def _checkpoint_summary(self, repo_id: str) -> dict[str, Any] | None:
        return self.summary

    def push_checkpoint(self, run_id: str, **kwargs: Any) -> dict[str, Any]:
        if self.delay:
            time.sleep(self.delay)
        if self.fail is not None:
            raise self.fail
        local_dir = Path(kwargs["local_dir"])
        snapshot = {
            "repo": kwargs.get("repo"),
            "label": kwargs.get("label"),
            "round": kwargs.get("round"),
            "step": kwargs.get("step"),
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
                if p.is_file() and p.suffix in {".json", ".jsonl", ".csv", ".log"}
            },
        }
        self.pushes.append((run_id, snapshot))
        return {"label": kwargs.get("label") or "upload-000001"}


def _work_dir(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    out.mkdir()
    (out / "model.pt").write_bytes(b"weights")
    return out


def test_reporter_import_stays_lazy() -> None:
    env = dict(os.environ)
    root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = str(root / "src")
    code = (
        "import sys, dualstate_hub, dualstate_hub.training; "
        "banned = [name for name in ('torch', 'transformers', 'sklearn') "
        "if name in sys.modules]; "
        "assert not banned, banned"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_reporter_logs_metrics_and_saves_archive(tmp_path: Path) -> None:
    api = _FakeApi()
    out = _work_dir(tmp_path)
    png = tmp_path / "loss.png"
    png.write_bytes(b"png")
    reporter = CheckpointReporter(
        api,
        run_id="run_x",
        repo="alice/pt-run",
        framework="pytorch",
        mode="local",
        metadata={"note": "x"},
        config={
            "hub_token": "not-a-real-token",
            "image_token_index": 32000,
            "training_args": {"api_key": "not-a-real-key", "lr": 1e-3},
        },
        artifacts={"diagram": png},
    )
    assert reporter.label_prefix == "upload"
    reporter.log({"loss": 2.0, "skip": "text"}, step=1, epoch=1.0)
    reporter.log({"loss": 1.5})  # auto step 2
    upload = reporter.save(files=out, round=2, step=20)

    assert upload == {"label": "upload-000001"}
    assert len(api.pushes) == 1
    run_id, snapshot = api.pushes[0]
    assert run_id == "run_x"
    assert snapshot["label"] is None  # delegated to push_checkpoint's mode-aware default
    assert snapshot["repo"] == "alice/pt-run"
    assert snapshot["round"] == 2
    assert snapshot["step"] == 20
    assert "history.csv" in snapshot["files"]
    assert "summary.json" in snapshot["files"]
    assert "config.json" in snapshot["files"]
    assert "saved/model.pt" in snapshot["files"]
    assert "extra/loss.png" in snapshot["files"]
    assert snapshot["artifacts"]["saved/model.pt"] == "checkpoint"
    assert snapshot["artifacts"]["extra/loss.png"] == "diagram"
    config = json.loads(snapshot["contents"]["config.json"])
    assert config["framework"] == "pytorch"
    assert config["mode"] == "local"
    assert config["hub_token"] == "<REDACTED>"
    assert config["image_token_index"] == 32000
    assert config["training_args"]["api_key"] == "<REDACTED>"
    assert config["training_args"]["lr"] == 1e-3
    assert config["run_metadata"]["note"] == "x"
    assert snapshot["metrics"]["loss"] == 1.5

    rows = list(csv.DictReader(io.StringIO(snapshot["contents"]["history.csv"])))
    assert [row["step"] for row in rows] == ["1", "2"]
    assert float(rows[0]["loss"]) == 2.0
    assert float(rows[1]["loss"]) == 1.5


def test_reporter_mode_aware_default_label_prefix() -> None:
    assert CheckpointReporter(mode="local").label_prefix == "upload"
    assert CheckpointReporter(mode="federated").label_prefix == "round"
    assert CheckpointReporter(mode="simulation").label_prefix == "round"
    assert CheckpointReporter(mode="local", label_prefix="site1-round").label_prefix == (
        "site1-round"
    )


def test_reporter_explicit_prefix_resolves_next_label(tmp_path: Path) -> None:
    api = _FakeApi(summary={"uploads": [{"label": "site1-round-0003"}]})
    reporter = CheckpointReporter(
        api,
        run_id="run_x",
        repo="alice/site1",
        mode="federated",
        label_prefix="site1-round",
    )
    reporter.log({"loss": 1.0}, step=1)
    reporter.save()
    assert api.pushes[0][1]["label"] == "site1-round-0004"


def test_reporter_auto_creates_run_with_framework_and_mode() -> None:
    api = _FakeApi()
    reporter = CheckpointReporter(
        api,
        framework="pytorch",
        mode="local",
        metadata={"title": "PT run"},
    )
    reporter.log({"loss": 1.0}, step=1)
    reporter.save()
    assert api.created_runs
    created = api.created_runs[0]
    assert created["title"] == "PT run"
    assert created["framework"] == "pytorch"
    assert created["mode"] == "local"
    assert api.pushes[0][0] == "run_created"


def test_reporter_metrics_override_and_log_text(tmp_path: Path) -> None:
    api = _FakeApi()
    reporter = CheckpointReporter(api, run_id="run_x", repo="alice/ckpt")
    reporter.log({"loss": 1.0}, step=1)
    reporter.save(metrics={"custom": 1.5}, log_text="train finished\n")
    snapshot = api.pushes[0][1]
    assert snapshot["metrics"] == {"custom": 1.5}
    assert snapshot["contents"]["train.log"] == "train finished\n"


def test_reporter_passes_primary_metric_and_metric_meta_with_overrides() -> None:
    api = _FakeApi()
    meta = {
        "mean_token_accuracy": {
            "label": "Token accuracy",
            "role": "accuracy",
            "split": "train",
            "direction": "higher",
        }
    }
    reporter = CheckpointReporter(
        api,
        run_id="run_x",
        repo="alice/ckpt",
        primary_metric="val_accuracy",
        metric_meta=meta,
    )
    reporter.log({"loss": 1.0, "val_accuracy": 0.9}, step=1)
    reporter.save()
    snapshot = api.pushes[0][1]
    assert snapshot["primary_metric"] == "val_accuracy"
    assert snapshot["metric_meta"] == meta

    override_meta = {"val_accuracy": {"role": "accuracy", "split": "val", "direction": "higher"}}
    reporter.save(primary_metric="val_loss", metric_meta=override_meta)
    snapshot = api.pushes[1][1]
    assert snapshot["primary_metric"] == "val_loss"
    assert snapshot["metric_meta"] == override_meta


def test_reporter_context_manager_joins_background_uploads(tmp_path: Path) -> None:
    api = _FakeApi(delay=0.05)
    with CheckpointReporter(api, run_id="run_x", repo="alice/ckpt", background=True) as reporter:
        reporter.log({"loss": 1.0}, step=1)
        result = reporter.save()
        assert result is None
    assert len(api.pushes) == 1
    assert reporter.errors == []


def test_reporter_failure_is_recorded_or_raised() -> None:
    failing = _FakeApi(fail=RuntimeError("registry down"))
    reporter = CheckpointReporter(failing, run_id="run_x", repo="alice/ckpt")
    reporter.log({"loss": 1.0}, step=1)
    reporter.save()
    assert len(reporter.errors) == 1
    assert "registry down" in str(reporter.errors[0])

    strict = CheckpointReporter(failing, run_id="run_x", repo="alice/ckpt", fail_on_error=True)
    strict.log({"loss": 1.0}, step=1)
    with pytest.raises(RuntimeError):
        strict.save()


def test_reporter_finish_joins_background_and_fail_on_error_surfaces() -> None:
    api = _FakeApi(fail=RuntimeError("registry down"), delay=0.05)
    reporter = CheckpointReporter(
        api, run_id="run_x", repo="alice/ckpt", background=True, fail_on_error=True
    )
    reporter.log({"loss": 1.0}, step=1)
    reporter.save()
    with pytest.raises(RuntimeError):
        reporter.finish()


def test_reporter_redacts_auto_created_run_metadata() -> None:
    api = _FakeApi()
    reporter = CheckpointReporter(
        api,
        framework="pytorch",
        mode="local",
        metadata={
            "title": "Run with hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh",
            "hub_token": "hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh",
            "api_key": "sk-proj-" + "abcdefghijklmnopqrstuvwxyz123456",
            "note": "WANDB_API_KEY=0123456789abcdef0123456789abcdef01234567",
        },
    )
    reporter.log({"loss": 1.0}, step=1)
    reporter.save()
    created = api.created_runs[0]
    assert "hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh" not in str(created)
    assert "sk-proj-" not in str(created)
    assert "0123456789abcdef" not in str(created)
    assert created["metadata"]["hub_token"] == "<REDACTED>"
    assert created["metadata"]["api_key"] == "<REDACTED>"


def test_reporter_metrics_override_filters_and_redacts(tmp_path: Path) -> None:
    api = _FakeApi()
    reporter = CheckpointReporter(api, run_id="run_x", repo="alice/ckpt")
    reporter.log({"loss": 1.0}, step=1)
    reporter.save(
        metrics={
            "loss": 1.0,
            "mean_token_accuracy": 0.69,
            "hub_token": None,
            "api_key": "sk-proj-" + "abcdefghijklmnopqrstuvwxyz123456",
            "nested": {"token": "x"},
            "flag": True,
        }
    )
    snapshot = api.pushes[0][1]
    assert snapshot["metrics"] == {
        "loss": 1.0,
        "mean_token_accuracy": 0.69,
        "api_key": "<REDACTED>",
    }


def test_reporter_scrubs_log_artifacts_and_skips_credential_files(tmp_path: Path) -> None:
    api = _FakeApi()
    save_dir = tmp_path / "epoch-1"
    save_dir.mkdir()
    (save_dir / "weights.pt").write_bytes(b"weights")
    (save_dir / "training_args.bin").write_bytes(b"hf_" + b"abcdefghijklmnopqrstuvwxyzabcdefgh")
    (save_dir / ".env").write_text("HUB_TOKEN=hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh\n")
    (save_dir / "tokenizer.model").write_bytes(b"vocab")
    train_log = tmp_path / "train.log"
    train_log.write_text(
        "loss=0.5 WANDB_API_KEY=0123456789abcdef0123456789abcdef01234567\n",
        encoding="utf-8",
    )
    reporter = CheckpointReporter(
        api, run_id="run_x", repo="alice/ckpt", artifacts={"log": train_log}
    )
    reporter.log({"loss": 0.5}, step=1)
    reporter.save(files=save_dir)
    snapshot = api.pushes[0][1]
    assert "saved/weights.pt" in snapshot["files"]
    assert "saved/tokenizer.model" in snapshot["files"]
    assert "saved/training_args.bin" not in snapshot["files"]
    assert "saved/.env" not in snapshot["files"]
    assert snapshot["artifacts"]["extra/train.log"] == "log"
    logged = snapshot["contents"]["extra/train.log"]
    assert logged == "loss=0.5 WANDB_API_KEY=<REDACTED>\n"


def test_reporter_scrubs_log_artifact_with_invalid_utf8_bytes(tmp_path: Path) -> None:
    api = _FakeApi()
    log_path = tmp_path / "train.log"
    log_path.write_bytes(b"\xff WANDB_API_KEY=0123456789abcdef0123456789abcdef01234567\n")
    reporter = CheckpointReporter(
        api, run_id="run_x", repo="alice/ckpt", artifacts={"log": log_path}
    )
    reporter.log({"loss": 0.5}, step=1)
    reporter.save()
    logged = api.pushes[0][1]["contents"]["extra/train.log"]
    assert "0123456789abcdef0123456789abcdef01234567" not in logged
    assert "WANDB_API_KEY=<REDACTED>" in logged
    assert "\ufffd" in logged


def test_reporter_log_node_writes_node_files_and_keeps_root_aggregate() -> None:
    api = _FakeApi()
    reporter = CheckpointReporter(api, run_id="run_x", repo="alice/ckpt", mode="simulation")
    reporter.begin()
    reporter.log({"train_loss": 1.0, "cuda_memory": 100}, step=1, epoch=1)
    reporter.log({"train_loss": 0.5}, step=2, epoch=1)
    reporter.log_node("client-0", {"train_loss": 0.9, "cuda_memory": 500}, step=1, epoch=1)
    reporter.log_node("client-0", {"train_loss": 0.4}, step=2, epoch=1)
    reporter.log_node("client-1", {"train_loss": 1.4}, step=1, epoch=1)
    reporter.log_node("client-1", {"train_loss": 0.6}, step=2, epoch=1)
    reporter.save()

    snapshot = api.pushes[0][1]
    assert "nodes/client-0/history.csv" in snapshot["files"]
    assert "nodes/client-0/summary.json" in snapshot["files"]
    assert "nodes/client-1/history.csv" in snapshot["files"]
    assert "nodes/client-1/summary.json" in snapshot["files"]
    for rel in (
        "nodes/client-0/history.csv",
        "nodes/client-0/summary.json",
        "nodes/client-1/history.csv",
        "nodes/client-1/summary.json",
    ):
        assert snapshot["artifacts"][rel] == "metric"

    root_rows = list(csv.DictReader(io.StringIO(snapshot["contents"]["history.csv"])))
    assert [row["step"] for row in root_rows] == ["1", "2"]
    assert float(root_rows[0]["train_loss"]) == 1.0
    assert float(root_rows[1]["train_loss"]) == 0.5
    node0 = list(csv.DictReader(io.StringIO(snapshot["contents"]["nodes/client-0/history.csv"])))
    assert [row["step"] for row in node0] == ["1", "2"]
    assert float(node0[0]["train_loss"]) == 0.9
    assert float(node0[0]["cuda_memory"]) == 500.0
    assert float(node0[1]["train_loss"]) == 0.4
    node1 = list(csv.DictReader(io.StringIO(snapshot["contents"]["nodes/client-1/history.csv"])))
    assert [row["step"] for row in node1] == ["1", "2"]
    assert float(node1[0]["train_loss"]) == 1.4

    summary = json.loads(snapshot["contents"]["nodes/client-0/summary.json"])
    assert summary["total_steps"] == 2
    assert summary["last"]["train_loss"] == 0.4
    assert snapshot["metrics"]["train_loss"] == 0.5
    assert "client-0" not in json.dumps(snapshot["metrics"])

    system_rows = [json.loads(line) for line in snapshot["contents"]["system.jsonl"].splitlines()]
    assert len(system_rows) == 1
    assert system_rows[0]["step"] == 1
    assert system_rows[0]["cuda_memory"] == 100


def test_reporter_log_node_validates_ids_and_rejects_case_collisions() -> None:
    api = _FakeApi()
    reporter = CheckpointReporter(api, run_id="run_x", repo="alice/ckpt")
    for bad in (
        "",
        "..",
        "../x",
        "client/0",
        "client 0",
        "-client",
        ".client",
        "a..b",
        "a...b",
        "a" * 65,
    ):
        with pytest.raises(CheckpointManifestError):
            reporter.log_node(bad, {"loss": 1.0}, step=1)
    with pytest.raises(CheckpointManifestError):
        reporter.log_node(123, {"loss": 1.0}, step=1)  # type: ignore[arg-type]
    reporter.log_node("client-0", {"loss": 1.0}, step=1)
    with pytest.raises(CheckpointManifestError):
        reporter.log_node("Client-0", {"loss": 2.0}, step=1)
    with pytest.raises(CheckpointManifestError):
        reporter.log_node("CLIENT-0", {"loss": 2.0}, step=2)
    reporter.begin()
    reporter.log_node("Client-0", {"loss": 2.0}, step=1)
    reporter.save()
    assert "nodes/Client-0/history.csv" in api.pushes[0][1]["files"]


def test_reporter_node_step_counters_are_independent_and_begin_resets() -> None:
    api = _FakeApi()
    reporter = CheckpointReporter(api, run_id="run_x", repo="alice/ckpt", mode="simulation")
    reporter.begin()
    reporter.log({"root_loss": 1.0})
    reporter.log_node("client-0", {"train_loss": 1.0})
    reporter.log_node("client-0", {"train_loss": 0.5})
    reporter.log_node("client-1", {"train_loss": 2.0})
    reporter.log({"root_loss": 0.5})
    reporter.save()

    snapshot = api.pushes[0][1]
    root_rows = list(csv.DictReader(io.StringIO(snapshot["contents"]["history.csv"])))
    assert [row["step"] for row in root_rows] == ["0", "1"]
    node0 = list(csv.DictReader(io.StringIO(snapshot["contents"]["nodes/client-0/history.csv"])))
    assert [row["step"] for row in node0] == ["1", "2"]
    node1 = list(csv.DictReader(io.StringIO(snapshot["contents"]["nodes/client-1/history.csv"])))
    assert [row["step"] for row in node1] == ["1"]

    reporter.begin()
    reporter.log({"root_loss": 3.0}, step=1)
    reporter.log_node("client-0", {"train_loss": 3.0})
    reporter.save()
    snapshot = api.pushes[1][1]
    assert "nodes/client-1/history.csv" not in snapshot["files"]
    node0 = list(csv.DictReader(io.StringIO(snapshot["contents"]["nodes/client-0/history.csv"])))
    assert [row["step"] for row in node0] == ["1"]
    assert float(node0[0]["train_loss"]) == 3.0


def test_reporter_log_node_normalises_out_of_order_steps() -> None:
    api = _FakeApi()
    reporter = CheckpointReporter(api, run_id="run_x", repo="alice/ckpt", mode="simulation")
    reporter.begin()
    reporter.log_node("client-0", {"train_loss": 0.4}, step=2, epoch=1)
    reporter.log_node("client-0", {"train_loss": 0.9}, step=1, epoch=1)
    reporter.save()

    snapshot = api.pushes[0][1]
    rows = list(csv.DictReader(io.StringIO(snapshot["contents"]["nodes/client-0/history.csv"])))
    assert [row["step"] for row in rows] == ["1", "2"]
    assert float(rows[0]["train_loss"]) == 0.9
    assert float(rows[1]["train_loss"]) == 0.4
    summary = json.loads(snapshot["contents"]["nodes/client-0/summary.json"])
    assert summary["total_steps"] == 2
    assert summary["last"]["train_loss"] == 0.4
    assert summary["min"]["train_loss"] == 0.4
    assert summary["max"]["train_loss"] == 0.9


def test_archive_node_files_normalise_unsorted_duplicate_rows() -> None:
    files = build_node_metrics_files(
        {
            "client-0": [
                {"step": 2, "loss": 0.4},
                {"step": 1, "loss": 0.9, "_internal": "x"},
                {"step": 1, "loss": 0.8},
            ]
        }
    )
    rows = list(csv.DictReader(io.StringIO(files["nodes/client-0/history.csv"][1].decode())))
    assert [row["step"] for row in rows] == ["1", "2"]
    assert float(rows[0]["loss"]) == 0.8
    assert "_internal" not in rows[0]
    summary = json.loads(files["nodes/client-0/summary.json"][1])
    assert summary["last"]["loss"] == 0.4


def test_archive_node_files_validate_ids_and_reject_case_duplicates() -> None:
    with pytest.raises(CheckpointManifestError):
        build_node_metrics_files({"../bad": [{"step": 1, "loss": 1.0}]})
    with pytest.raises(CheckpointManifestError):
        build_node_metrics_files({"client-0": [], "Client-0": []})
    files = build_node_metrics_files({"client-0": [{"step": 1, "loss": 1.0}]})
    assert set(files) == {"nodes/client-0/history.csv", "nodes/client-0/summary.json"}
    assert files["nodes/client-0/history.csv"][0] == "metric"
    assert files["nodes/client-0/summary.json"][0] == "metric"
