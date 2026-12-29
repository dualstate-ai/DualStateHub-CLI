"""Tests for the Flower federated learning example apps."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import tomllib

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
QUICKSTART_DIR = EXAMPLES / "quickstart-ds-hub"
LLM_DIR = EXAMPLES / "flowertune-llm-ds-hub"
QUICKSTART_SOURCE = QUICKSTART_DIR / "quickstart_ds_hub"
LLM_SOURCE = LLM_DIR / "flowertune_llm_ds_hub"

APP_SOURCES = {
    "quickstart-ds-hub": QUICKSTART_SOURCE,
    "flowertune-llm-ds-hub": LLM_SOURCE,
}


def _import_app(project_dir: Path, package: str, module: str):
    path = str(project_dir)
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module(f"{package}.{module}")


def _load_pyproject(project_dir: Path) -> dict[str, Any]:
    return tomllib.loads((project_dir / "pyproject.toml").read_text(encoding="utf-8"))


def _flatten_config(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten_config(value, name))
        else:
            flat[name] = value
    return flat


# ---------------------------------------------------------------------------
# Static structure and contract checks (no ML dependencies required)
# ---------------------------------------------------------------------------


def test_flower_apps_have_expected_structure() -> None:
    for project_dir, package_dir in (
        (QUICKSTART_DIR, QUICKSTART_SOURCE),
        (LLM_DIR, LLM_SOURCE),
    ):
        assert (project_dir / "pyproject.toml").is_file()
        assert (project_dir / "README.md").is_file()
        assert (project_dir / "LICENSE").is_file()
        assert (package_dir / "__init__.py").is_file()
        assert (package_dir / "client_app.py").is_file()
        assert (package_dir / "server_app.py").is_file()
    assert (QUICKSTART_SOURCE / "task.py").is_file()
    assert (LLM_SOURCE / "dataset.py").is_file()
    assert (LLM_SOURCE / "models.py").is_file()


def test_flower_apps_use_modern_flower_message_api() -> None:
    forbidden = (
        "NumPyClient",
        "start_numpy_client",
        "start_simulation",
        "flwr_datasets",
        "load_metric",
    )
    for name, package_dir in APP_SOURCES.items():
        for source in package_dir.glob("*.py"):
            text = source.read_text(encoding="utf-8")
            for token in forbidden:
                assert token not in text, (name, source.name, token)
        for filename in ("client_app.py", "server_app.py"):
            text = (package_dir / filename).read_text(encoding="utf-8")
            assert "ClientApp" in text or "ServerApp" in text, (name, filename)


def test_flower_apps_do_not_depend_on_huggingface_hub() -> None:
    for name, package_dir in APP_SOURCES.items():
        for source in package_dir.glob("*.py"):
            text = source.read_text(encoding="utf-8")
            assert "import huggingface_hub" not in text, (name, source.name)
            assert "from huggingface_hub" not in text, (name, source.name)
            assert "hf_hub_download" not in text, (name, source.name)
        pyproject = (package_dir.parent / "pyproject.toml").read_text(encoding="utf-8")
        assert "huggingface_hub" not in pyproject
        assert "hf_transfer" not in pyproject
        assert "dualstate-hub>=0.5.1" in pyproject


def test_flower_apps_force_offline_transformers_and_local_file_loading() -> None:
    for name, package_dir in APP_SOURCES.items():
        init_text = (package_dir / "__init__.py").read_text(encoding="utf-8")
        assert 'HF_HUB_OFFLINE"] = "1"' in init_text, name
        assert 'HF_DATASETS_OFFLINE"] = "1"' in init_text, name
        assert "setdefault" not in init_text, name
        combined = "\n".join(
            source.read_text(encoding="utf-8") for source in package_dir.glob("*.py")
        )
        assert "local_files_only=True" in combined, name


def test_quickstart_pyproject_config_is_configurable() -> None:
    pyproject = _load_pyproject(QUICKSTART_DIR)
    config = pyproject["tool"]["flwr"]["app"]["config"]
    for key in (
        "num-server-rounds",
        "model-name",
        "model-revision",
        "dataset-name",
        "dataset-revision",
        "batch-size",
        "max-seq-length",
        "num-labels",
        "push-to-hub",
        "checkpoint-repo",
        "run-title",
        "run-organization",
    ):
        assert key in config, key
    assert config["push-to-hub"] is False
    assert config["checkpoint-repo"] == ""
    components = pyproject["tool"]["flwr"]["app"]["components"]
    assert components["clientapp"] == "quickstart_ds_hub.client_app:app"
    assert components["serverapp"] == "quickstart_ds_hub.server_app:app"


def test_flowertune_pyproject_config_is_configurable() -> None:
    pyproject = _load_pyproject(LLM_DIR)
    config = _flatten_config(pyproject["tool"]["flwr"]["app"]["config"])
    for key in (
        "num-server-rounds",
        "model.name",
        "model.quantization",
        "model.lora.r",
        "model.lora.alpha",
        "model.lora.target-modules",
        "dataset.name",
        "train.seq-length",
        "train.batch-size",
        "push-to-hub",
        "output-repo",
        "checkpoint-repo",
        "run-title",
        "run-organization",
    ):
        assert key in config, key
    assert config["output-repo"] == ""
    assert config["checkpoint-repo"] == ""
    components = pyproject["tool"]["flwr"]["app"]["components"]
    assert components["clientapp"] == "flowertune_llm_ds_hub.client_app:app"
    assert components["serverapp"] == "flowertune_llm_ds_hub.server_app:app"


def test_flower_apps_do_not_cap_torch_in_base_dependencies() -> None:
    for project_dir in (QUICKSTART_DIR, LLM_DIR):
        pyproject = _load_pyproject(project_dir)
        dependencies = pyproject["project"]["dependencies"]
        torch_dep = next(dep for dep in dependencies if dep.startswith("torch"))
        assert torch_dep == "torch>=2.4.0"
        rocm = pyproject["project"]["optional-dependencies"]["rocm"]
        assert any(dep.startswith("torch") and "<2.15" in dep for dep in rocm)


def test_flower_reporting_helpers_cover_metrics_and_checkpoint_rounds() -> None:
    pytest.importorskip("flwr")
    from contextlib import ExitStack

    quick_reporting = _import_app(QUICKSTART_DIR, "quickstart_ds_hub", "reporting")
    llm_reporting = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "reporting")

    assert quick_reporting.repo_ref("prajjwal1/bert-tiny", "main", key="model-name") == {
        "namespace": "prajjwal1",
        "name": "bert-tiny",
        "revision": "main",
    }
    with pytest.raises(ValueError, match="namespace/name"):
        quick_reporting.validate_repo_id("no-slash")
    with pytest.raises(ValueError, match="checkpoint-repo is empty"):
        llm_reporting.validate_repo_id("")

    assert quick_reporting.build_metric_row(
        {"train_loss": 1.2, "train_accuracy": 0.6, "num-examples": 4},
        {"loss": 0.7, "accuracy": 0.8, "num-examples": 4},
    ) == {
        "train_loss": 1.2,
        "train_accuracy": 0.6,
        "val_loss": 0.7,
        "val_accuracy": 0.8,
    }
    assert llm_reporting.build_metric_row(
        {"train_loss": 1.1},
        {"loss": 0.9, "num-examples": 2},
    ) == {"train_loss": 1.1, "val_loss": 0.9}

    run_calls: list[dict[str, Any]] = []
    reporter_init: dict[str, Any] = {}

    class FakeRun:
        id = "run-123"
        namespace = "ns"

    class FakeApi:
        def __enter__(self):
            return self

        def __exit__(self, *args: object):
            return None

        def create_training_run(self, **kwargs: Any) -> FakeRun:
            run_calls.append(kwargs)
            return FakeRun()

    class FakeReporter:
        def __init__(self, api: Any, **kwargs: Any) -> None:
            reporter_init.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args: object):
            return None

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(quick_reporting, "DualStateApi", FakeApi)
        monkeypatch.setattr(quick_reporting, "CheckpointReporter", FakeReporter)
        with ExitStack() as stack:
            run, _, repo_id = quick_reporting.create_reporting(
                stack,
                {"run-organization": "org"},
                base_model=quick_reporting.repo_ref("ns/model", "main", key="model-name"),
                datasets=[quick_reporting.repo_ref("ns/data", "main", key="dataset-name")],
                metadata={"integration": "flower", "rounds": 5},
            )
    finally:
        monkeypatch.undo()

    assert run.id == "run-123"
    assert repo_id == "ns/example-quickstart-ds-hub"
    assert run_calls[0]["mode"] == "simulation"
    assert run_calls[0]["framework"] == "federated"
    assert run_calls[0]["organization"] == "org"
    assert reporter_init["run_id"] == "run-123"
    assert reporter_init["repo"] == "ns/example-quickstart-ds-hub"
    assert reporter_init["primary_metric"] == "val_accuracy"

    step_payload_a = SimpleNamespace(
        content={
            "config": {
                "step-metrics": json.dumps(
                    [
                        {"step": 1, "train_loss": 1.0, "train_accuracy": 0.5},
                        {
                            "step": 2,
                            "train_loss": 0.8,
                            "train_accuracy": 0.6,
                            "learning_rate": 0.1,
                        },
                    ]
                )
            }
        }
    )
    step_payload_b = SimpleNamespace(
        content={
            "config": {
                "step-metrics": json.dumps(
                    [
                        {"step": 1, "train_loss": 2.0, "train_accuracy": 0.7},
                        {
                            "step": 2,
                            "train_loss": 1.0,
                            "train_accuracy": 0.8,
                            "grad_norm": 1.5,
                        },
                    ]
                )
            }
        }
    )
    assert quick_reporting.aggregate_step_metrics(
        [step_payload_a, step_payload_b, SimpleNamespace(content={})]
    ) == [
        {"step": 1, "train_accuracy": 0.6, "train_loss": 1.5},
        {
            "step": 2,
            "grad_norm": 1.5,
            "learning_rate": 0.1,
            "train_accuracy": 0.7,
            "train_loss": 0.9,
        },
    ]

    logged: list[tuple[dict[str, float], dict[str, Any]]] = []
    saved: list[tuple[list[str], dict[str, Any]]] = []
    began: list[bool] = []

    class RoundReporter:
        def begin(self) -> None:
            began.append(True)

        def log(self, row: dict[str, float], **kwargs: Any) -> None:
            logged.append((row, kwargs))

        def save(self, files: Path, **kwargs: Any) -> SimpleNamespace:
            saved.append((sorted(path.name for path in Path(files).iterdir()), kwargs))
            return SimpleNamespace(repo_id="ns/repo", label="round-0001")

    def write_checkpoint(directory: Path, arrays: Any) -> None:
        (directory / "model.pt").write_text(str(arrays), encoding="utf-8")

    quick_reporting.report_round(
        RoundReporter(),
        2,
        "weights",
        {"train_loss": 0.9, "train_accuracy": 0.7},
        {"loss": 0.8, "accuracy": 0.75},
        write_checkpoint=write_checkpoint,
        step_metrics=[
            {"step": 1, "train_loss": 1.0, "train_accuracy": 0.5},
            {"step": 2, "train_loss": 0.8, "train_accuracy": 0.6},
        ],
    )
    assert began == [True]
    assert logged == [
        ({"train_loss": 1.0, "train_accuracy": 0.5}, {"step": 1, "epoch": 2}),
        ({"train_loss": 0.8, "train_accuracy": 0.6}, {"step": 2, "epoch": 2}),
        ({"val_loss": 0.8, "val_accuracy": 0.75}, {"step": 2, "epoch": 2}),
    ]
    assert saved == [(["model.pt"], {"round": 2, "step": 2})]

    logged.clear()
    saved.clear()
    began.clear()
    quick_reporting.report_round(
        RoundReporter(),
        1,
        "weights",
        {"train_loss": 1.0, "train_accuracy": 0.5},
        {"loss": 0.8, "accuracy": 0.75},
        write_checkpoint=write_checkpoint,
    )
    assert began == [True]
    assert logged == [
        (
            {
                "train_loss": 1.0,
                "train_accuracy": 0.5,
                "val_loss": 0.8,
                "val_accuracy": 0.75,
            },
            {"step": 1, "epoch": 1},
        )
    ]
    assert saved == [(["model.pt"], {"round": 1, "step": 1})]


def _flower_reply(
    *,
    client_id: object = None,
    steps: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
) -> SimpleNamespace:
    config: dict[str, Any] = {}
    if client_id is not None:
        config["client-id"] = client_id
    if steps is not None:
        config["step-metrics"] = json.dumps(steps)
    content: dict[str, Any] = {}
    if config:
        content["config"] = config
    if metrics is not None:
        content["metrics"] = metrics
    return SimpleNamespace(content=content)


def test_flower_report_round_logs_per_client_node_curves() -> None:
    pytest.importorskip("flwr")
    quick = _import_app(QUICKSTART_DIR, "quickstart_ds_hub", "reporting")

    train_replies = [
        _flower_reply(
            client_id="client-0",
            steps=[
                {"step": 1, "train_loss": 1.0, "train_accuracy": 0.5},
                {"step": 2, "train_loss": 0.8, "train_accuracy": 0.6},
            ],
            metrics={"train_loss": 0.9, "train_accuracy": 0.55},
        ),
        _flower_reply(
            client_id="client-1",
            steps=[
                {"step": 1, "train_loss": 2.0, "train_accuracy": 0.7},
                {"step": 2, "train_loss": 1.5, "train_accuracy": 0.75},
                {"step": 3, "train_loss": 1.2, "train_accuracy": 0.8},
            ],
            metrics={"train_loss": 1.5, "train_accuracy": 0.75},
        ),
        _flower_reply(
            client_id="client-0",
            steps=[{"step": 2, "train_loss": 0.6, "train_accuracy": 0.65}],
            metrics={"train_loss": 0.6, "train_accuracy": 0.65},
        ),
        _flower_reply(
            client_id="client-2",
            steps=[{"step": 1, "train_loss": 0.5, "train_accuracy": 0.7}],
            metrics={"train_loss": 0.5, "train_accuracy": 0.7},
        ),
        _flower_reply(
            client_id="../bad",
            steps=[{"step": 1, "train_loss": 9.0, "train_accuracy": 0.1}],
            metrics={"train_loss": 9.0, "train_accuracy": 0.1},
        ),
        _flower_reply(
            steps=[{"step": 1, "train_loss": 0.7, "train_accuracy": 0.6}],
            metrics={"train_loss": 0.7, "train_accuracy": 0.6},
        ),
        _flower_reply(
            client_id="client-4",
            metrics={"train_loss": 0.4, "train_accuracy": 0.8},
        ),
    ]
    eval_replies = [
        _flower_reply(client_id="client-0", metrics={"loss": 0.7, "accuracy": 0.75}),
        _flower_reply(client_id="client-1", metrics={"loss": 0.6, "accuracy": 0.8}),
        _flower_reply(client_id="client-4", metrics={"loss": 0.4, "accuracy": 0.9}),
        _flower_reply(client_id="../../bad", metrics={"loss": 0.1, "accuracy": 0.1}),
        _flower_reply(client_id="client-5", metrics={"loss": 0.3, "accuracy": 0.95}),
    ]

    step_metrics = quick.aggregate_step_metrics(train_replies)
    assert step_metrics[0]["step"] == 1
    assert step_metrics[0]["train_loss"] == pytest.approx((1.0 + 2.0 + 0.5 + 9.0 + 0.7) / 5)
    assert step_metrics[0]["train_accuracy"] == pytest.approx((0.5 + 0.7 + 0.7 + 0.1 + 0.6) / 5)

    node_payloads = quick.build_node_metrics(
        quick.collect_train_nodes(train_replies),
        quick.collect_eval_nodes(eval_replies),
    )
    assert [payload["client-id"] for payload in node_payloads] == [
        "client-0",
        "client-1",
        "client-2",
        "client-4",
        "client-5",
    ]
    by_id = {payload["client-id"]: payload for payload in node_payloads}
    assert by_id["client-0"]["step-rows"] == [
        {"step": 1, "train_loss": 1.0, "train_accuracy": 0.5},
        {"step": 2, "train_loss": 0.6, "train_accuracy": 0.65},
    ]
    assert by_id["client-1"]["eval-row"] == {"val_loss": 0.6, "val_accuracy": 0.8}
    assert by_id["client-2"]["eval-row"] == {}
    assert by_id["client-4"]["step-rows"] == []
    assert by_id["client-4"]["train-row"] == {"train_loss": 0.4, "train_accuracy": 0.8}
    assert by_id["client-5"]["step-rows"] == []

    logged: list[tuple[dict[str, float], dict[str, Any]]] = []
    node_logged: list[tuple[str, dict[str, float], dict[str, Any]]] = []
    saved: list[dict[str, Any]] = []

    class RoundReporter:
        def begin(self) -> None:
            pass

        def log(self, row: dict[str, float], **kwargs: Any) -> None:
            logged.append((row, kwargs))

        def log_node(self, node_id: str, row: dict[str, float], **kwargs: Any) -> None:
            node_logged.append((node_id, row, kwargs))

        def save(self, files: Path, **kwargs: Any) -> SimpleNamespace:
            saved.append(kwargs)
            return SimpleNamespace(repo_id="ns/repo", label="round-0004")

    def write_checkpoint(directory: Path, arrays: Any) -> None:
        (directory / "model.pt").write_text(str(arrays), encoding="utf-8")

    quick.report_round(
        RoundReporter(),
        4,
        "weights",
        {"train_loss": 1.3, "train_accuracy": 0.7},
        {"loss": 0.6, "accuracy": 0.8},
        write_checkpoint=write_checkpoint,
        step_metrics=step_metrics,
        node_metrics=node_payloads,
    )

    assert logged[-1] == ({"val_loss": 0.6, "val_accuracy": 0.8}, {"step": 3, "epoch": 4})
    assert node_logged == [
        (
            "client-0",
            {"train_loss": 1.0, "train_accuracy": 0.5},
            {"step": 1, "epoch": 4},
        ),
        (
            "client-0",
            {"train_loss": 0.6, "train_accuracy": 0.65},
            {"step": 2, "epoch": 4},
        ),
        (
            "client-0",
            {"val_loss": 0.7, "val_accuracy": 0.75},
            {"step": 2, "epoch": 4},
        ),
        (
            "client-1",
            {"train_loss": 2.0, "train_accuracy": 0.7},
            {"step": 1, "epoch": 4},
        ),
        (
            "client-1",
            {"train_loss": 1.5, "train_accuracy": 0.75},
            {"step": 2, "epoch": 4},
        ),
        (
            "client-1",
            {"train_loss": 1.2, "train_accuracy": 0.8},
            {"step": 3, "epoch": 4},
        ),
        (
            "client-1",
            {"val_loss": 0.6, "val_accuracy": 0.8},
            {"step": 3, "epoch": 4},
        ),
        (
            "client-2",
            {"train_loss": 0.5, "train_accuracy": 0.7},
            {"step": 1, "epoch": 4},
        ),
        (
            "client-4",
            {
                "train_loss": 0.4,
                "train_accuracy": 0.8,
                "val_loss": 0.4,
                "val_accuracy": 0.9,
            },
            {"step": 1, "epoch": 4},
        ),
        (
            "client-5",
            {"val_loss": 0.3, "val_accuracy": 0.95},
            {"step": 1, "epoch": 4},
        ),
    ]
    assert saved == [{"round": 4, "step": 3}]


def test_flower_reporting_strategy_pairs_train_and_eval_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flwr")
    quick = _import_app(QUICKSTART_DIR, "quickstart_ds_hub", "reporting")
    captured: list[tuple[Any, ...]] = []
    strategy = quick.ReportingFedAvg(
        on_round=lambda *args: captured.append(args),
        fraction_train=1.0,
        fraction_evaluate=1.0,
    )
    train_replies = [
        _flower_reply(
            client_id="client-0",
            steps=[{"step": 1, "train_loss": 1.0, "train_accuracy": 0.5}],
            metrics={"train_loss": 1.0, "train_accuracy": 0.5},
        )
    ]
    eval_replies = [
        _flower_reply(client_id="client-0", metrics={"loss": 0.8, "accuracy": 0.6}),
        _flower_reply(client_id="client-1", metrics={"loss": 0.7, "accuracy": 0.7}),
    ]
    monkeypatch.setattr(
        quick.FedAvg,
        "aggregate_train",
        lambda self, server_round, replies: ({"weights": 1}, {"train_loss": 1.0}),
    )
    monkeypatch.setattr(
        quick.FedAvg,
        "aggregate_evaluate",
        lambda self, server_round, replies: {"loss": 0.75},
    )
    arrays, train_metrics = strategy.aggregate_train(2, train_replies)
    assert arrays == {"weights": 1}
    assert train_metrics == {"train_loss": 1.0}
    assert captured == []

    eval_metrics = strategy.aggregate_evaluate(2, eval_replies)
    assert eval_metrics == {"loss": 0.75}
    assert len(captured) == 1
    server_round, round_arrays, step_metrics, out_train, out_eval, node_metrics = captured[0]
    assert server_round == 2
    assert round_arrays == {"weights": 1}
    assert step_metrics == [{"step": 1, "train_loss": 1.0, "train_accuracy": 0.5}]
    assert out_train == {"train_loss": 1.0}
    assert out_eval == {"loss": 0.75}
    assert [payload["client-id"] for payload in node_metrics] == ["client-0", "client-1"]
    assert node_metrics[0]["step-rows"] == [{"step": 1, "train_loss": 1.0, "train_accuracy": 0.5}]
    assert node_metrics[0]["eval-row"] == {"val_loss": 0.8, "val_accuracy": 0.6}
    assert node_metrics[1]["step-rows"] == []
    assert node_metrics[1]["eval-row"] == {"val_loss": 0.7, "val_accuracy": 0.7}


def test_flowertune_reporting_preserves_per_client_curves() -> None:
    pytest.importorskip("flwr")
    llm = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "reporting")
    train_replies = [
        _flower_reply(
            client_id="client-0",
            steps=[
                {"step": 1, "train_loss": 1.2, "learning_rate": 0.1},
                {"step": 2, "train_loss": 0.9},
            ],
            metrics={"train_loss": 1.0},
        ),
        _flower_reply(
            client_id="client-1",
            steps=[{"step": 1, "train_loss": 2.0}],
            metrics={"train_loss": 2.0},
        ),
    ]
    eval_replies = [
        _flower_reply(client_id="client-0", metrics={"loss": 0.8}),
        _flower_reply(client_id="client-2", metrics={"loss": 0.7}),
    ]
    payloads = llm.build_node_metrics(
        llm.collect_train_nodes(train_replies),
        llm.collect_eval_nodes(eval_replies),
    )
    by_id = {payload["client-id"]: payload for payload in payloads}
    assert set(by_id) == {"client-0", "client-1", "client-2"}
    assert by_id["client-0"]["eval-row"] == {"val_loss": 0.8}
    assert by_id["client-1"]["eval-row"] == {}
    assert by_id["client-2"]["step-rows"] == []
    assert by_id["client-2"]["eval-row"] == {"val_loss": 0.7}

    node_logged: list[tuple[str, dict[str, float], dict[str, Any]]] = []

    class RoundReporter:
        def begin(self) -> None:
            pass

        def log(self, row: dict[str, float], **kwargs: Any) -> None:
            pass

        def log_node(self, node_id: str, row: dict[str, float], **kwargs: Any) -> None:
            node_logged.append((node_id, row, kwargs))

        def save(self, files: Path, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(repo_id="ns/repo", label="round-0001")

    def write_checkpoint(directory: Path, arrays: Any) -> None:
        (directory / "adapter_config.json").write_text("{}", encoding="utf-8")

    llm.report_round(
        RoundReporter(),
        1,
        "weights",
        {"train_loss": 1.5},
        {"loss": 0.8},
        write_checkpoint=write_checkpoint,
        step_metrics=[{"step": 1, "train_loss": 1.5}],
        node_metrics=payloads,
    )
    assert ("client-0", {"val_loss": 0.8}, {"step": 2, "epoch": 1}) in node_logged
    assert ("client-1", {"train_loss": 2.0}, {"step": 1, "epoch": 1}) in node_logged
    assert ("client-2", {"val_loss": 0.7}, {"step": 1, "epoch": 1}) in node_logged


def test_flower_reporting_skips_zero_example_shards_and_normalises_steps() -> None:
    pytest.importorskip("flwr")
    quick = _import_app(QUICKSTART_DIR, "quickstart_ds_hub", "reporting")
    llm = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "reporting")

    eval_replies = [
        _flower_reply(
            client_id="client-0",
            metrics={"num-examples": 0, "loss": 0.0, "accuracy": 0.0},
        ),
        _flower_reply(
            client_id="client-1",
            metrics={"num-examples": 2, "loss": 0.5, "accuracy": 0.8},
        ),
        _flower_reply(client_id="client-2", metrics={"num-examples": 0, "loss": 0.0}),
        _flower_reply(
            client_id="client-1",
            metrics={"num-examples": 2, "loss": float("nan"), "accuracy": 0.9},
        ),
    ]
    for mod in (quick, llm):
        eval_nodes = mod.collect_eval_nodes(eval_replies)
        assert set(eval_nodes) == {"client-1"}
        assert eval_nodes["client-1"]["eval-row"]["val_loss"] == 0.5
    assert quick.collect_eval_nodes(eval_replies)["client-1"]["eval-row"] == {
        "val_loss": 0.5,
        "val_accuracy": 0.9,
    }

    train_replies = [
        _flower_reply(
            client_id="client-0",
            steps=[{"step": 1, "train_loss": 0.0, "train_accuracy": 0.0}],
            metrics={"num-examples": 0, "train_loss": 0.0, "train_accuracy": 0.0},
        ),
        _flower_reply(
            client_id="client-1",
            steps=[{"step": 1, "train_loss": 1.0, "train_accuracy": 0.5}],
            metrics={"num-examples": 4, "train_loss": 1.0, "train_accuracy": 0.5},
        ),
    ]
    quick_nodes = quick.collect_train_nodes(train_replies)
    assert quick_nodes["client-0"]["train-row"] == {}
    assert quick_nodes["client-1"]["train-row"] == {"train_loss": 1.0, "train_accuracy": 0.5}
    llm_nodes = llm.collect_train_nodes(train_replies)
    assert llm_nodes["client-0"]["train-row"] == {}
    assert llm_nodes["client-1"]["train-row"] == {"train_loss": 1.0}

    edge_reply = _flower_reply(
        client_id="client-0",
        steps=[
            {"step": float("inf"), "train_loss": 1.0},
            {"step": 0.5, "train_loss": 2.0},
            {"step": True, "train_loss": 3.0},
            {"step": 3, "train_loss": 4.0},
            {"step": 3, "train_loss": 5.0},
        ],
    )
    expected_edge = [
        {"step": 1, "train_loss": 1.0},
        {"step": 2, "train_loss": 2.0},
        {"step": 3, "train_loss": 5.0},
    ]
    assert quick.parse_step_rows(edge_reply) == expected_edge
    assert llm.parse_step_rows(edge_reply) == expected_edge
    assert quick._normalise_node_payloads(
        [
            {
                "client-id": "client-0",
                "step-rows": [
                    {"step": float("inf"), "train_loss": 1.0},
                    {"step": True, "train_loss": 2.0},
                    {"step": 0.5, "train_loss": 3.0},
                    {"step": 1, "train_loss": 4.0},
                ],
            }
        ]
    ) == [
        {
            "client-id": "client-0",
            "step-rows": [{"step": 1, "train_loss": 4.0}],
            "train-row": {},
            "eval-row": {},
        }
    ]

    duplicate_step_reply = _flower_reply(
        client_id="client-1",
        steps=[
            {"step": 1, "train_loss": 10.0},
            {"step": 1, "train_loss": 2.0},
        ],
    )
    assert quick.aggregate_step_metrics([duplicate_step_reply]) == [{"step": 1, "train_loss": 2.0}]
    assert llm.aggregate_step_metrics([duplicate_step_reply]) == [{"step": 1, "train_loss": 2.0}]

    logged: list[tuple[dict[str, float], dict[str, Any]]] = []
    saved: list[dict[str, Any]] = []

    class RoundReporter:
        def begin(self) -> None:
            pass

        def log(self, row: dict[str, float], **kwargs: Any) -> None:
            logged.append((row, kwargs))

        def log_node(self, node_id: str, row: dict[str, float], **kwargs: Any) -> None:
            pass

        def save(self, files: Path, **kwargs: Any) -> None:
            saved.append(kwargs)

    def write_checkpoint(directory: Path, arrays: Any) -> None:
        (directory / "model.pt").write_text(str(arrays), encoding="utf-8")

    quick.report_round(
        RoundReporter(),
        1,
        "weights",
        {"train_loss": 1.5, "train_accuracy": 0.5},
        {"loss": 0.7, "accuracy": 0.8},
        write_checkpoint=write_checkpoint,
        step_metrics=[
            {"step": 3, "train_loss": 0.9},
            {"step": 1, "train_loss": 1.5},
        ],
    )
    assert logged[-1] == ({"val_loss": 0.7, "val_accuracy": 0.8}, {"step": 3, "epoch": 1})
    assert saved == [{"round": 1, "step": 3}]


def test_flower_apps_reference_upstream_attribution() -> None:
    quickstart_readme = (QUICKSTART_DIR / "README.md").read_text(encoding="utf-8")
    assert "flwr new @flwrlabs/quickstart-huggingface" in quickstart_readme
    assert "https://github.com/adap/flower/tree/main/examples/quickstart-huggingface" in (
        quickstart_readme
    )
    llm_readme = (LLM_DIR / "README.md").read_text(encoding="utf-8")
    assert "https://github.com/adap/flower/tree/main/examples/flowertune-llm" in llm_readme
    assert "flwr new @flwrlabs/quickstart-huggingface" in llm_readme
    for name, package_dir in APP_SOURCES.items():
        reference = (
            "examples/quickstart-huggingface"
            if name == "quickstart-ds-hub"
            else "examples/flowertune-llm"
        )
        for source in package_dir.glob("*.py"):
            if source.name == "__init__.py":
                continue
            assert reference in source.read_text(encoding="utf-8"), (name, source.name)


# ---------------------------------------------------------------------------
# Fixtures shared by the dependency-gated tests
# ---------------------------------------------------------------------------


def _write_tiny_tokenizer(model_dir: Path, *, causal: bool) -> dict[str, int]:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    model_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<pad>": 0,
        "<unk>": 1,
        "<s>": 2,
        "</s>": 3,
        "[PAD]": 4,
        "[UNK]": 5,
        "[CLS]": 6,
        "[SEP]": 7,
        "good": 8,
        "bad": 9,
        "movie": 10,
        "###": 11,
        "Instruction:": 12,
        "Response:": 13,
        "write": 14,
        "test": 15,
        "hello": 16,
        "world": 17,
    }
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    if causal:
        fast = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            pad_token="<pad>",
            unk_token="<unk>",
            bos_token="<s>",
            eos_token="</s>",
        )
    else:
        fast = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            pad_token="[PAD]",
            unk_token="[UNK]",
            cls_token="[CLS]",
            sep_token="[SEP]",
        )
    fast.save_pretrained(model_dir)
    return vocab


def _write_tiny_sequence_classifier(model_dir: Path, vocab_size: int) -> None:
    from transformers import BertConfig, BertForSequenceClassification

    config = BertConfig(
        vocab_size=vocab_size,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=2,
    )
    BertForSequenceClassification(config).save_pretrained(model_dir)


def _write_tiny_causal_lm(model_dir: Path, vocab_size: int) -> None:
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
    )
    LlamaForCausalLM(config).save_pretrained(model_dir)


def _write_quickstart_dataset(dataset_dir: Path) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "text": "good movie" if index % 2 == 0 else "bad movie",
            "label": index % 2,
            "title": f"item {index}",
        }
        for index in range(24)
    ]
    (dataset_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    (dataset_dir / "dataset_info.json").write_text('{"features": {}}', encoding="utf-8")


def _write_llm_dataset(dataset_dir: Path) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"instruction": "write test", "response": "hello world"} for _ in range(16)]
    (dataset_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    (dataset_dir / "dataset_info.json").write_text('{"features": {}}', encoding="utf-8")


def _write_llm_eval_dataset(eval_dir: Path) -> None:
    target = eval_dir / "full"
    target.mkdir(parents=True, exist_ok=True)
    rows = [{"text": "write test", "code": f"hello world {index}"} for index in range(4)]
    (target / "validation.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )


def _write_legacy_bert_snapshot(model_dir: Path) -> None:
    from transformers import BertConfig, BertForSequenceClassification

    tokens = [
        "<pad>",
        "<unk>",
        "<s>",
        "</s>",
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "good",
        "bad",
        "movie",
        "###",
        "Instruction:",
        "Response:",
        "write",
        "test",
        "hello",
        "world",
    ]
    model_dir.mkdir(parents=True, exist_ok=True)
    config = BertConfig(
        vocab_size=len(tokens),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=2,
    )
    BertForSequenceClassification(config).save_pretrained(model_dir)
    for path in list(model_dir.iterdir()):
        if path.name != "model.safetensors":
            path.unlink()
    legacy_config = {
        "hidden_size": 16,
        "hidden_act": "gelu",
        "initializer_range": 0.02,
        "vocab_size": len(tokens),
        "hidden_dropout_prob": 0.1,
        "num_attention_heads": 2,
        "type_vocab_size": 2,
        "max_position_embeddings": 512,
        "num_hidden_layers": 1,
        "intermediate_size": 32,
        "attention_probs_dropout_prob": 0.1,
    }
    (model_dir / "config.json").write_text(json.dumps(legacy_config), encoding="utf-8")
    (model_dir / "vocab.txt").write_text("\n".join(tokens) + "\n", encoding="utf-8")


def _make_message(content, *, message_type: str = "train"):
    from flwr.app import Message
    from flwr.app.message_type import MessageType
    from flwr.supercore.task_identity import TaskIdentity

    TaskIdentity.run_id = 1
    TaskIdentity.task_id = 1
    TaskIdentity.node_id = 0
    selected_type = MessageType.EVALUATE if message_type == "evaluate" else MessageType.TRAIN
    return Message(content=content, dst_node_id=0, message_type=selected_type)


# ---------------------------------------------------------------------------
# quickstart-ds-hub tests
# ---------------------------------------------------------------------------


def test_quickstart_resolution_errors_are_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    task = _import_app(QUICKSTART_DIR, "quickstart_ds_hub", "task")
    task._SNAPSHOT_CACHE.clear()

    with pytest.raises(ValueError, match="model-name is empty"):
        task.resolve_snapshot("", repo_type="model")
    with pytest.raises(ValueError, match="dataset-name is empty"):
        task.resolve_snapshot("", repo_type="dataset")

    from dualstate_hub import AuthError, RepositoryNotFoundError

    def raise_auth(*args: Any, **kwargs: Any):
        raise AuthError("401 unauthorized")

    monkeypatch.setattr(task, "snapshot_download", raise_auth)
    with pytest.raises(RuntimeError, match="ds_hub auth login"):
        task.resolve_snapshot("ns/private", repo_type="model")

    def raise_not_found(*args: Any, **kwargs: Any):
        raise RepositoryNotFoundError("not found")

    monkeypatch.setattr(task, "snapshot_download", raise_not_found)
    with pytest.raises(RuntimeError, match="ds_hub repo info"):
        task.resolve_snapshot("ns/missing", repo_type="dataset")


def test_quickstart_trains_and_evaluates_from_local_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    task = _import_app(QUICKSTART_DIR, "quickstart_ds_hub", "task")

    model_dir = tmp_path / "model"
    dataset_dir = tmp_path / "dataset"
    vocab = _write_tiny_tokenizer(model_dir, causal=False)
    _write_tiny_sequence_classifier(model_dir, len(vocab))
    _write_quickstart_dataset(dataset_dir)

    calls: list[tuple[str, str]] = []

    def fake_snapshot(repo_id: str, *, repo_type: str = "model", **kwargs: Any) -> str:
        calls.append((repo_id, repo_type))
        return str(model_dir if repo_type == "model" else dataset_dir)

    monkeypatch.setattr(task, "snapshot_download", fake_snapshot)
    task._DATA_CACHE.clear()
    task._SNAPSHOT_CACHE.clear()

    trainloader, testloader = task.load_data(
        0,
        2,
        "ns/bert-tiny",
        "ns/imdb",
        max_seq_length=16,
        batch_size=4,
    )
    assert len(trainloader.dataset) + len(testloader.dataset) == 12
    assert "title" not in trainloader.dataset.column_names
    assert ("ns/bert-tiny", "model") in calls
    assert ("ns/imdb", "dataset") in calls

    model = task.get_model("ns/bert-tiny", num_labels=2)
    assert calls.count(("ns/bert-tiny", "model")) == 1
    train_loss, train_accuracy, history = task.train_fn(
        model, trainloader, epochs=1, device=torch.device("cpu")
    )
    assert train_loss >= 0.0
    assert 0.0 <= train_accuracy <= 1.0
    assert history
    assert history[0]["step"] == 1
    assert {"train_loss", "train_accuracy"} <= set(history[0])
    loss, accuracy = task.test_fn(model, testloader, torch.device("cpu"))
    assert loss >= 0.0
    assert 0.0 <= accuracy <= 1.0


def test_dataset_loaders_ignore_metadata_json(tmp_path: Path) -> None:
    pytest.importorskip("datasets")
    task = _import_app(QUICKSTART_DIR, "quickstart_ds_hub", "task")
    csv_snapshot = tmp_path / "csv-snapshot"
    csv_snapshot.mkdir()
    (csv_snapshot / "dataset_info.json").write_text('{"features": []}', encoding="utf-8")
    (csv_snapshot / "train.csv").write_text(
        "text,label,title\ngood movie,1,a\nbad movie,0,b\n", encoding="utf-8"
    )
    dataset = task.load_local_dataset(csv_snapshot)
    assert len(dataset) == 2
    assert set(dataset.column_names) == {"text", "labels"}

    llm_dataset = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "dataset")
    csv_snapshot = tmp_path / "llm-csv-snapshot"
    csv_snapshot.mkdir()
    (csv_snapshot / "dataset_info.json").write_text('{"features": []}', encoding="utf-8")
    (csv_snapshot / "train.csv").write_text(
        "instruction,response\nwrite test,hello world\n",
        encoding="utf-8",
    )
    dataset = llm_dataset.load_local_dataset(csv_snapshot)
    assert len(dataset) == 1
    assert "### Instruction:" in dataset[0]["text"]


def test_quickstart_supports_legacy_tokenizer_and_model_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    task = _import_app(QUICKSTART_DIR, "quickstart_ds_hub", "task")
    model_dir = tmp_path / "legacy-bert"
    _write_legacy_bert_snapshot(model_dir)
    monkeypatch.setattr(task, "snapshot_download", lambda repo_id, **kwargs: str(model_dir))
    task._SNAPSHOT_CACHE.clear()
    tokenizer = task.get_tokenizer("legacy/bert-tiny", max_seq_length=16)
    assert tokenizer.pad_token is not None
    model = task.get_model("legacy/bert-tiny", num_labels=2)
    assert model.config.num_labels == 2


def test_quickstart_legacy_bert_fallbacks_are_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    task = _import_app(QUICKSTART_DIR, "quickstart_ds_hub", "task")
    model_dir = tmp_path / "roberta"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "roberta"}), encoding="utf-8")
    monkeypatch.setattr(task, "snapshot_download", lambda repo_id, **kwargs: str(model_dir))

    class FailingAutoModel:
        calls = 0

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any):
            cls.calls += 1
            raise ValueError("synthetic model failure")

    class FailingAutoTokenizer:
        calls = 0

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any):
            cls.calls += 1
            raise ValueError("synthetic tokenizer failure")

    monkeypatch.setattr(task, "AutoModelForSequenceClassification", FailingAutoModel)
    monkeypatch.setattr(task, "AutoTokenizer", FailingAutoTokenizer)
    monkeypatch.setattr(task, "BertTokenizerFast", FailingAutoTokenizer)
    monkeypatch.setattr(task, "BertTokenizer", FailingAutoTokenizer)
    task._SNAPSHOT_CACHE.clear()

    with pytest.raises(ValueError, match="synthetic model failure"):
        task.get_model("ns/roberta", num_labels=2)
    assert FailingAutoModel.calls == 1

    with pytest.raises(ValueError, match="synthetic tokenizer failure"):
        task.get_tokenizer("ns/roberta", max_seq_length=16)
    assert FailingAutoTokenizer.calls == 1


def test_quickstart_evaluate_returns_metrics_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    pytest.importorskip("flwr")
    from flwr.app import ArrayRecord, RecordDict

    task = _import_app(QUICKSTART_DIR, "quickstart_ds_hub", "task")
    client = _import_app(QUICKSTART_DIR, "quickstart_ds_hub", "client_app")
    model_dir = tmp_path / "model"
    dataset_dir = tmp_path / "dataset"
    vocab = _write_tiny_tokenizer(model_dir, causal=False)
    _write_tiny_sequence_classifier(model_dir, len(vocab))
    _write_quickstart_dataset(dataset_dir)
    monkeypatch.setattr(
        task,
        "snapshot_download",
        lambda repo_id, **kwargs: str(
            model_dir if kwargs.get("repo_type") == "model" else dataset_dir
        ),
    )
    task._DATA_CACHE.clear()
    task._SNAPSHOT_CACHE.clear()
    trainloader, testloader = task.load_data(
        0, 2, "ns/bert-tiny", "ns/imdb", max_seq_length=16, batch_size=4
    )
    model = task.get_model("ns/bert-tiny", num_labels=2)
    monkeypatch.setattr(client, "load_data", lambda *args, **kwargs: (trainloader, testloader))
    monkeypatch.setattr(client, "get_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(client, "test_fn", lambda *args, **kwargs: (0.5, 0.75))
    context = SimpleNamespace(
        node_config={"partition-id": 0, "num-partitions": 2},
        run_config={
            "model-name": "ns/bert-tiny",
            "dataset-name": "ns/imdb",
            "model-revision": "main",
            "dataset-revision": "main",
            "max-seq-length": 16,
            "batch-size": 4,
            "num-labels": 2,
        },
    )
    msg = _make_message(
        RecordDict({"arrays": ArrayRecord(model.state_dict())}),
        message_type="evaluate",
    )
    reply = client.evaluate(msg, context)
    assert "arrays" not in reply.content
    assert reply.content["config"]["client-id"] == "client-0"
    assert reply.content["metrics"]["accuracy"] == 0.75
    assert reply.content["metrics"]["num-examples"] == len(testloader.dataset)


def test_quickstart_train_attaches_client_id_and_step_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("flwr")
    from flwr.app import ArrayRecord, RecordDict

    client = _import_app(QUICKSTART_DIR, "quickstart_ds_hub", "client_app")
    model = torch.nn.Linear(2, 2)
    trainloader = SimpleNamespace(dataset=[1, 2, 3])
    monkeypatch.setattr(client, "load_data", lambda *args, **kwargs: (trainloader, None))
    monkeypatch.setattr(client, "get_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(
        client,
        "train_fn",
        lambda *args, **kwargs: (0.5, 0.8, [{"step": 1, "train_loss": 0.6}]),
    )
    context = SimpleNamespace(
        node_config={"partition-id": 1, "num-partitions": 2},
        run_config={
            "model-name": "ns/bert-tiny",
            "dataset-name": "ns/imdb",
            "model-revision": "main",
            "dataset-revision": "main",
            "max-seq-length": 16,
            "batch-size": 4,
            "num-labels": 2,
        },
    )
    msg = _make_message(
        RecordDict({"arrays": ArrayRecord(model.state_dict())}),
        message_type="train",
    )
    reply = client.train(msg, context)
    assert reply.content["config"]["client-id"] == "client-1"
    assert json.loads(reply.content["config"]["step-metrics"]) == [{"step": 1, "train_loss": 0.6}]
    assert reply.content["metrics"]["train_loss"] == 0.5
    assert reply.content["metrics"]["train_accuracy"] == 0.8
    assert reply.content["metrics"]["num-examples"] == 3


def test_quickstart_server_bool_parsing() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("flwr")
    server = _import_app(QUICKSTART_DIR, "quickstart_ds_hub", "server_app")
    assert server._as_bool("false") is False
    assert server._as_bool("true") is True
    assert server._as_bool(0) is False
    assert server._as_bool(None, True) is True


def test_quickstart_simulation_smoke(tmp_path: Path) -> None:
    pytest.importorskip("flwr")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    flwr_bin = shutil.which("flwr")
    if flwr_bin is None:
        pytest.skip("flwr CLI is not on PATH")

    from flwr.cli.constant import LOCAL_SUPERLINK_HTTP_API_PORT

    port = int(LOCAL_SUPERLINK_HTTP_API_PORT)
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            pytest.skip("a local Flower SuperLink is already running")

    model_dir = tmp_path / "model"
    dataset_dir = tmp_path / "dataset"
    vocab = _write_tiny_tokenizer(model_dir, causal=False)
    _write_tiny_sequence_classifier(model_dir, len(vocab))
    _write_quickstart_dataset(dataset_dir)

    patch_dir = tmp_path / "patch"
    patch_dir.mkdir()
    (patch_dir / "sitecustomize.py").write_text(
        "\n".join(
            [
                "import os",
                "import dualstate_hub",
                "_orig = dualstate_hub.snapshot_download",
                "def _fake(repo_id, **kwargs):",
                "    override = os.environ.get(",
                '        f\'DSHUB_TEST_{kwargs.get("repo_type", "model").upper()}_DIR\')',
                "    return override if override else _orig(repo_id, **kwargs)",
                "dualstate_hub.snapshot_download = _fake",
            ]
        ),
        encoding="utf-8",
    )
    flwr_home = tmp_path / "flwr-home"
    env = dict(os.environ)
    env.update(
        {
            "DSHUB_TEST_MODEL_DIR": str(model_dir),
            "DSHUB_TEST_DATASET_DIR": str(dataset_dir),
            "FLWR_HOME": str(flwr_home),
            "FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION": "1",
            "FLWR_DISABLE_UPDATE_CHECK": "1",
            "PATH": f"{Path(flwr_bin).parent}:{env.get('PATH', '')}",
            "PYTHONPATH": os.pathsep.join(
                filter(
                    None,
                    [
                        str(patch_dir),
                        str(ROOT / "src"),
                        str(QUICKSTART_DIR),
                        env.get("PYTHONPATH"),
                    ],
                )
            ),
        }
    )
    try:
        result = subprocess.run(
            [
                flwr_bin,
                "run",
                ".",
                "--stream",
                "--federation-config",
                "num-supernodes=2",
                "--run-config",
                "num-server-rounds=1 batch-size=4 max-seq-length=16 local-epochs=1",
            ],
            cwd=QUICKSTART_DIR,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    finally:
        _terminate_local_superlink(flwr_home)

    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert "Strategy execution finished" in result.stdout
    assert "accuracy" in result.stdout


def _terminate_local_superlink(flwr_home: Path) -> None:
    marker = str(flwr_home)
    proc = Path("/proc")
    if not proc.is_dir():
        return
    entries: list[tuple[int, list[str]]] = []
    for pid_dir in proc.iterdir():
        if not pid_dir.name.isdigit():
            continue
        try:
            cmdline = (pid_dir / "cmdline").read_bytes().decode(errors="ignore")
        except OSError:
            continue
        entries.append((int(pid_dir.name), [arg for arg in cmdline.split("\x00") if arg]))
    superlink_pids = {
        pid
        for pid, args in entries
        if any("flower-superlink" in arg for arg in args) and any(marker in arg for arg in args)
    }
    target_pids = set(superlink_pids)
    for pid, args in entries:
        if not any("flower-superexec" in arg for arg in args):
            continue
        for index, arg in enumerate(args):
            if arg == "--parent-pid" and index + 1 < len(args):
                try:
                    parent_pid = int(args[index + 1])
                except ValueError:
                    continue
                if parent_pid in superlink_pids:
                    target_pids.add(pid)
    for pid in target_pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


# ---------------------------------------------------------------------------
# flowertune-llm-ds-hub tests
# ---------------------------------------------------------------------------


def test_flowertune_builds_lora_config_and_resolves_local_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    pytest.importorskip("peft")
    models = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "models")
    dataset = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "dataset")

    lora = models.build_lora_config(
        r=8,
        alpha=16,
        dropout=0.05,
        target_modules="q_proj,k_proj",
        use_dora=False,
    )
    assert lora.r == 8
    assert lora.lora_alpha == 16
    assert set(lora.target_modules) == {"q_proj", "k_proj"}

    model_dir = tmp_path / "model"
    dataset_dir = tmp_path / "dataset"
    eval_dir = tmp_path / "eval"
    vocab = _write_tiny_tokenizer(model_dir, causal=True)
    _write_tiny_causal_lm(model_dir, len(vocab))
    _write_llm_dataset(dataset_dir)
    _write_llm_eval_dataset(eval_dir)

    def fake_snapshot(repo_id: str, *, repo_type: str = "model", **kwargs: Any) -> Path:
        if repo_type == "model":
            return model_dir
        if repo_id == "ns/mbpp":
            return eval_dir
        return dataset_dir

    monkeypatch.setattr(models, "resolve_snapshot", fake_snapshot)
    monkeypatch.setattr(dataset, "resolve_snapshot", fake_snapshot)

    trainset = dataset.load_data(0, 2, "flwrlabs/code-alpaca-20k", seed=42)
    assert len(trainset) == 8
    assert "### Instruction:" in trainset[0]["text"]
    evalset = dataset.load_eval_data(
        "ns/mbpp",
        config="full",
        split="validation",
        samples=1,
    )
    assert len(evalset) == 1
    assert "### Instruction:" in evalset[0]["text"]
    assert "### Response:" in evalset[0]["text"]
    assert "hello world" in evalset[0]["text"]

    shard0 = dataset.load_eval_data(
        "ns/mbpp",
        config="full",
        split="validation",
        samples=4,
        partition_id=0,
        num_partitions=2,
    )
    shard1 = dataset.load_eval_data(
        "ns/mbpp",
        config="full",
        split="validation",
        samples=4,
        partition_id=1,
        num_partitions=2,
    )
    assert len(shard0) == len(shard1) == 2
    texts0 = {shard0[index]["text"] for index in range(len(shard0))}
    texts1 = {shard1[index]["text"] for index in range(len(shard1))}
    assert texts0.isdisjoint(texts1)
    assert len(texts0 | texts1) == 4

    tokenizer = models.get_tokenizer("ns/smollm2", max_seq_length=32)
    assert tokenizer.pad_token is not None
    model = models.get_model(
        "ns/smollm2",
        quantization=0,
        gradient_checkpointing=False,
        lora_r=8,
        lora_alpha=16,
        target_modules="q_proj,k_proj",
        dtype="float32",
    )
    state = models.get_adapter_state_dict(model)
    assert state
    assert all("lora" in key for key in state)
    models.set_adapter_state_dict(model, state)
    adapter_dir = tmp_path / "adapter"
    model.save_pretrained(adapter_dir, save_embedding_layers=False)
    adapter_config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter_config["base_model_name_or_path"] == "ns/smollm2"


def test_flowertune_quantization_and_dtype_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    models = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "models")
    assert models.parse_quantization(4) == 4
    assert models.parse_quantization("8") == 8
    assert models.parse_quantization("none") == 0
    with pytest.raises(ValueError, match="model.quantization"):
        models.parse_quantization(3)
    assert models.config_bool("true") is True
    assert models.config_bool("false") is False
    with pytest.raises(ValueError, match="boolean"):
        models.config_bool("maybe")
    assert models._resolve_dtype("auto", quantized=False) is torch.float32

    monkeypatch.setattr(models.torch.cuda, "is_available", lambda: False)
    assert models._resolve_dtype("auto", quantized=True) is torch.float32
    monkeypatch.setattr(models.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(models.torch.cuda, "is_bf16_supported", lambda: False)
    assert models._resolve_dtype("auto", quantized=True) is torch.float16
    monkeypatch.setattr(models.torch.cuda, "is_bf16_supported", lambda: True)
    assert models._resolve_dtype("auto", quantized=True) is torch.bfloat16
    assert models._resolve_dtype("auto", quantized=False, use_accelerator=True) is torch.bfloat16
    assert models._resolve_dtype("float16", quantized=False) is torch.float16
    with pytest.raises(ValueError, match="model.dtype"):
        models._resolve_dtype("int4", quantized=False)


def test_flowertune_rejects_missing_requested_split(tmp_path: Path) -> None:
    pytest.importorskip("datasets")
    dataset = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "dataset")
    dataset_dir = tmp_path / "train-only"
    _write_llm_dataset(dataset_dir)
    with pytest.raises(FileNotFoundError, match="validation"):
        dataset.load_local_dataset(dataset_dir, split="validation")


def test_flowertune_model_loading_can_avoid_accelerator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from transformers import LlamaForCausalLM

    models = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "models")
    model_dir = tmp_path / "model"
    vocab = _write_tiny_tokenizer(model_dir, causal=True)
    _write_tiny_causal_lm(model_dir, len(vocab))
    monkeypatch.setattr(models, "resolve_snapshot", lambda *args, **kwargs: model_dir)
    monkeypatch.setattr(models.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(models.torch.cuda, "is_bf16_supported", lambda: True)
    captured: list[dict[str, Any]] = []

    def fake_from_pretrained(path: str, **kwargs: Any):
        captured.append(kwargs)
        return LlamaForCausalLM.from_pretrained(path, local_files_only=True)

    monkeypatch.setattr(
        models.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(fake_from_pretrained),
    )
    models.get_model(
        "ns/smollm2",
        quantization=0,
        gradient_checkpointing=False,
        dtype="float32",
        allow_accelerator=False,
    )
    assert "device_map" not in captured[-1]
    models.get_model(
        "ns/smollm2",
        quantization=0,
        gradient_checkpointing=False,
        dtype="float32",
        allow_accelerator=True,
    )
    assert captured[-1]["device_map"] == "auto"


def test_flowertune_snapshot_cache_avoids_repeated_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "hub")
    hub._SNAPSHOT_CACHE.clear()
    calls: list[str] = []

    def fake_snapshot(repo_id: str, **kwargs: Any) -> str:
        calls.append(repo_id)
        return str(tmp_path)

    monkeypatch.setattr(hub, "snapshot_download", fake_snapshot)
    first = hub.resolve_snapshot("ns/model", repo_type="model")
    second = hub.resolve_snapshot("ns/model", repo_type="model")
    assert first == second == tmp_path
    assert calls == ["ns/model"]
    hub._SNAPSHOT_CACHE.clear()


def test_flowertune_push_helper_calls_sdk_only_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    hub = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "hub")
    server = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "server_app")

    adapter_dir = tmp_path / "final-adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    calls: list[tuple[str, str, bool, bool]] = []

    class FakeApi:
        def __enter__(self):
            return self

        def __exit__(self, *args: object):
            return None

        def create_repo(self, repo_id: str, **kwargs: Any) -> dict:
            calls.append(("create_repo", repo_id, kwargs["private"], kwargs["exist_ok"]))
            return {}

        def upload_folder(self, folder: str, repo_id: str, **kwargs: Any) -> dict:
            calls.append(("upload_folder", repo_id, kwargs.get("repo_type") == "model", True))
            assert folder == str(adapter_dir)
            return {"sha": "abc123"}

    monkeypatch.setattr(hub, "DualStateApi", FakeApi)
    upload = hub.publish_adapter(adapter_dir, "ns/flowertune-llm-lora", private=False)
    assert upload["sha"] == "abc123"
    assert calls == [
        ("create_repo", "ns/flowertune-llm-lora", False, True),
        ("upload_folder", "ns/flowertune-llm-lora", True, True),
    ]

    with pytest.raises(ValueError, match="output-repo is empty"):
        hub.publish_adapter(adapter_dir, "")

    with pytest.raises(ValueError, match="output-repo is empty"):
        hub.validate_push_target("")

    with pytest.raises(ValueError, match="namespace/name"):
        hub.validate_push_target("no-slash")
    with pytest.raises(ValueError, match="namespace/name"):
        hub.publish_adapter(adapter_dir, "no-slash")

    from dualstate_hub import AuthError

    class UnauthApi:
        def __enter__(self):
            return self

        def __exit__(self, *args: object):
            return None

        def whoami(self) -> dict:
            raise AuthError("401 unauthorized")

    monkeypatch.setattr(hub, "DualStateApi", UnauthApi)
    with pytest.raises(RuntimeError, match="ds_hub auth login"):
        hub.validate_push_target("ns/flowertune-llm-lora")

    pushed: list[tuple[str, str, bool]] = []

    def fake_publish(adapter_path: Path, repo_id: str, *, private: bool = False) -> dict:
        pushed.append((str(adapter_path), repo_id, private))
        return {"sha": "abc123"}

    monkeypatch.setattr(server, "publish_adapter", fake_publish)
    disabled = server.maybe_push_adapter(
        adapter_dir, {"push-to-hub": False, "output-repo": "ns/repo"}
    )
    assert disabled is None
    assert pushed == []

    enabled = server.maybe_push_adapter(
        adapter_dir,
        {"push-to-hub": "true", "output-repo": "ns/repo", "output-private": True},
    )
    assert enabled == {"sha": "abc123"}
    assert pushed == [(str(adapter_dir), "ns/repo", True)]


def test_flowertune_server_keeps_base_model_on_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("flwr")
    server = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "server_app")
    captured: dict[str, Any] = {}

    class FakeModel:
        def save_pretrained(self, path: Path, **kwargs: Any) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)

    def fake_get_model(name: str, **kwargs: Any) -> FakeModel:
        captured.update(kwargs)
        return FakeModel()

    class FakeStrategy:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def start(self, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(arrays=SimpleNamespace(to_torch_state_dict=lambda: {}))

    monkeypatch.setattr(server, "get_model", fake_get_model)
    monkeypatch.setattr(server, "get_adapter_state_dict", lambda model: {})
    monkeypatch.setattr(server, "set_adapter_state_dict", lambda model, state: None)
    monkeypatch.setattr(server, "FedAvg", FakeStrategy)
    monkeypatch.setattr(server, "ArrayRecord", lambda state: state)
    context = SimpleNamespace(
        run_config={
            "num-server-rounds": 1,
            "model.name": "ns/smollm2",
            "output-dir": str(tmp_path),
            "push-to-hub": False,
        }
    )
    server.main(SimpleNamespace(), context)
    assert captured["allow_accelerator"] is False
    assert "device_map" not in captured
    assert captured["dtype"] == "float32"
    assert captured["quantization"] == 0


def test_flowertune_step_history_callback_captures_logs() -> None:
    pytest.importorskip("flwr")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    client = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "client_app")
    callback = client._StepHistoryCallback()
    callback.on_log(
        None,
        SimpleNamespace(global_step=7),
        None,
        logs={"loss": 1.2, "learning_rate": 0.0002, "grad_norm": 0.5},
    )
    callback.on_log(None, SimpleNamespace(global_step=7), None, logs={"eval_loss": 1.0})
    callback.on_log(None, SimpleNamespace(global_step=0), None, logs={"loss": 0.9})
    callback.on_log(None, SimpleNamespace(global_step=8), None, logs={"loss": float("nan")})
    callback.on_log(
        None,
        SimpleNamespace(global_step=9),
        None,
        logs={"loss": 0.8, "learning_rate": float("inf"), "grad_norm": float("nan")},
    )
    assert callback.rows == [
        {"step": 7, "train_loss": 1.2, "learning_rate": 0.0002, "grad_norm": 0.5},
        {"step": 2, "train_loss": 0.9},
        {"step": 9, "train_loss": 0.8},
    ]


def test_flowertune_train_attaches_client_id_and_step_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    pytest.importorskip("flwr")
    from flwr.app import ArrayRecord, ConfigRecord, RecordDict

    client = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "client_app")

    class FakeTrainer:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def add_callback(self, callback: Any) -> None:
            callback.on_log(None, SimpleNamespace(global_step=1), None, logs={"loss": 0.5})
            callback.on_log(None, SimpleNamespace(global_step=2), None, logs={"loss": 0.25})

        def train(self) -> SimpleNamespace:
            return SimpleNamespace(training_loss=0.3)

    monkeypatch.setattr(client, "SFTConfig", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(client, "SFTTrainer", FakeTrainer)
    monkeypatch.setattr(client, "parse_quantization", lambda value: 0)
    monkeypatch.setattr(client, "load_data", lambda *args, **kwargs: ["sample"])
    monkeypatch.setattr(client, "get_tokenizer", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(client, "get_model", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(client, "set_adapter_state_dict", lambda *args: None)
    monkeypatch.setattr(client, "get_adapter_state_dict", lambda model: {"w": torch.zeros(1)})
    context = SimpleNamespace(
        node_config={"partition-id": 2, "num-partitions": 3},
        run_config={
            "num-server-rounds": 2,
            "model.name": "ns/smollm2",
            "dataset.name": "ns/alpaca",
            "train.seq-length": 32,
            "train.batch-size": 1,
            "train.epochs": 1,
        },
    )
    msg = _make_message(
        RecordDict(
            {
                "arrays": ArrayRecord({"w": torch.zeros(1)}),
                "config": ConfigRecord({"server-round": 1, "save-path": str(tmp_path)}),
            }
        ),
        message_type="train",
    )
    reply = client.train(msg, context)
    assert reply.content["config"]["client-id"] == "client-2"
    assert json.loads(reply.content["config"]["step-metrics"]) == [
        {"step": 1, "train_loss": 0.5},
        {"step": 2, "train_loss": 0.25},
    ]
    assert reply.content["metrics"]["train_loss"] == 0.3
    assert reply.content["metrics"]["num-examples"] == 1


def test_flowertune_evaluate_returns_metrics_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    pytest.importorskip("flwr")
    from flwr.app import ArrayRecord, ConfigRecord, RecordDict

    models = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "models")
    dataset = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "dataset")
    client = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "client_app")
    model_dir = tmp_path / "model"
    dataset_dir = tmp_path / "dataset"
    eval_dir = tmp_path / "eval"
    vocab = _write_tiny_tokenizer(model_dir, causal=True)
    _write_tiny_causal_lm(model_dir, len(vocab))
    _write_llm_dataset(dataset_dir)
    _write_llm_eval_dataset(eval_dir)

    def fake_snapshot(repo_id: str, *, repo_type: str = "model", **kwargs: Any) -> Path:
        if repo_type == "model":
            return model_dir
        if repo_id == "ns/mbpp":
            return eval_dir
        return dataset_dir

    monkeypatch.setattr(models, "resolve_snapshot", fake_snapshot)
    monkeypatch.setattr(dataset, "resolve_snapshot", fake_snapshot)
    model = models.get_model(
        "ns/smollm2",
        quantization=0,
        gradient_checkpointing=False,
        lora_r=8,
        lora_alpha=16,
        target_modules="q_proj,k_proj",
        dtype="float32",
    )
    context = SimpleNamespace(
        node_config={"partition-id": 0, "num-partitions": 2},
        run_config={
            "num-server-rounds": 1,
            "model.name": "ns/smollm2",
            "model.revision": "main",
            "model.quantization": 0,
            "model.gradient-checkpointing": False,
            "model.lora.r": 8,
            "model.lora.alpha": 16,
            "model.lora.dropout": 0.05,
            "model.lora.target-modules": "q_proj,k_proj",
            "model.lora.use-dora": False,
            "model.dtype": "float32",
            "dataset.name": "ns/alpaca",
            "dataset.revision": "main",
            "dataset.split": "train",
            "dataset.seed": 42,
            "dataset.eval-name": "ns/mbpp",
            "dataset.eval-revision": "main",
            "dataset.eval-config": "full",
            "dataset.eval-split": "validation",
            "dataset.eval-samples": 1,
            "train.seq-length": 32,
            "train.evaluate-batch-size": 1,
            "train.bf16": False,
        },
    )
    msg = _make_message(
        RecordDict(
            {
                "arrays": ArrayRecord(models.get_adapter_state_dict(model)),
                "config": ConfigRecord({"server-round": 1, "save-path": str(tmp_path / "results")}),
            }
        ),
        message_type="evaluate",
    )
    reply = client.evaluate(msg, context)
    assert "arrays" not in reply.content
    assert reply.content["config"]["client-id"] == "client-0"
    assert "loss" in reply.content["metrics"]
    assert reply.content["metrics"]["num-examples"] == 1


def test_flowertune_empty_eval_reply_carries_client_id(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("flwr")
    from flwr.app import ConfigRecord, RecordDict

    client = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "client_app")
    monkeypatch.setattr(client, "load_eval_data", lambda *args, **kwargs: [])
    context = SimpleNamespace(
        node_config={"partition-id": 1, "num-partitions": 2},
        run_config={
            "model.name": "ns/smollm2",
            "dataset.eval-name": "ns/mbpp",
            "train.seq-length": 32,
        },
    )
    msg = _make_message(
        RecordDict({"config": ConfigRecord({"server-round": 1, "save-path": "/tmp/out"})}),
        message_type="evaluate",
    )
    reply = client.evaluate(msg, context)
    assert "arrays" not in reply.content
    assert reply.content["metrics"]["num-examples"] == 0
    assert reply.content["config"]["client-id"] == "client-1"
    reporting = _import_app(LLM_DIR, "flowertune_llm_ds_hub", "reporting")
    assert reporting.collect_eval_nodes([reply]) == {}
