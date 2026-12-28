"""Tests for the NVIDIA FLARE quickstart-ds-hub example."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import tomllib

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
NVFLARE_DIR = EXAMPLES / "quickstart-ds-hub-nvflare"
NVFLARE_SOURCE = NVFLARE_DIR / "quickstart_ds_hub_nvflare"
PACKAGE = "quickstart_ds_hub_nvflare"


def _import_example_module(module: str):
    path = str(NVFLARE_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module(f"{PACKAGE}.{module}")


def _load_pyproject() -> dict[str, Any]:
    return tomllib.loads((NVFLARE_DIR / "pyproject.toml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Static structure and contract checks (no ML dependencies required)
# ---------------------------------------------------------------------------


def test_nvflare_example_has_expected_structure() -> None:
    assert (NVFLARE_DIR / "pyproject.toml").is_file()
    assert (NVFLARE_DIR / "README.md").is_file()
    assert (NVFLARE_DIR / "LICENSE").is_file()
    assert (NVFLARE_DIR / "job.py").is_file()
    for name in (
        "__init__.py",
        "config.py",
        "task.py",
        "client.py",
        "reporting.py",
        "persistor.py",
    ):
        assert (NVFLARE_SOURCE / name).is_file(), name


def test_nvflare_example_uses_current_nvflare_apis() -> None:
    forbidden = (
        "ModelLearner",
        "PTLearner",
        "ClientAPILauncherExecutor",
        "InProcessClientAPIExecutor",
        "PTInProcessClientAPIExecutor",
        "start_simulation",
        "initial_model=",
        "per_site_config=",
        "nvflare simulator",
    )
    for source in NVFLARE_DIR.rglob("*.py"):
        text = source.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, (source.name, token)
    job_text = (NVFLARE_DIR / "job.py").read_text(encoding="utf-8")
    client_text = (NVFLARE_SOURCE / "client.py").read_text(encoding="utf-8")
    persistor_text = (NVFLARE_SOURCE / "persistor.py").read_text(encoding="utf-8")
    assert "FedAvgRecipe" in job_text
    assert "SimEnv" in job_text
    assert "import nvflare.client as flare" in client_text
    for token in ("flare.init()", "flare.receive()", "flare.send("):
        assert token in client_text, token
    assert "PTFileModelPersistor" in persistor_text


def test_nvflare_example_does_not_depend_on_huggingface_hub() -> None:
    for source in NVFLARE_DIR.rglob("*.py"):
        text = source.read_text(encoding="utf-8")
        assert "import huggingface_hub" not in text, source.name
        assert "from huggingface_hub" not in text, source.name
        assert "hf_hub_download" not in text, source.name
    pyproject_text = (NVFLARE_DIR / "pyproject.toml").read_text(encoding="utf-8")
    assert "huggingface_hub" not in pyproject_text
    assert "hf_transfer" not in pyproject_text
    assert "dualstate-hub" in pyproject_text


def test_nvflare_example_pyproject_contract() -> None:
    pyproject = _load_pyproject()
    project = pyproject["project"]
    assert project["requires-python"] == ">=3.11"
    dependencies = project["dependencies"]
    assert "nvflare>=2.9.2,<2.10" in dependencies
    assert "dualstate-hub>=0.5.0" in dependencies
    assert "torch>=2.4.0" in dependencies
    assert "transformers>=4.30.0" in dependencies
    assert "datasets>=3.0.0" in dependencies
    joined = "\n".join(dependencies)
    assert "nvflare[" not in joined
    rocm = project["optional-dependencies"]["rocm"]
    assert "torch>=2.4.0,<2.15" in rocm
    assert project["optional-dependencies"]["cpu"] == ["torch>=2.4.0"]
    assert project["optional-dependencies"]["cuda"] == ["torch>=2.4.0"]
    assert pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [PACKAGE]
    authors = {author["name"] for author in project["authors"]}
    assert "NVIDIA CORPORATION" in authors


def test_nvflare_example_forces_offline_transformers_and_local_loading() -> None:
    init_text = (NVFLARE_SOURCE / "__init__.py").read_text(encoding="utf-8")
    assert 'HF_HUB_OFFLINE"] = "1"' in init_text
    assert 'HF_DATASETS_OFFLINE"] = "1"' in init_text
    assert 'TRANSFORMERS_OFFLINE"] = "1"' in init_text
    assert "setdefault" not in init_text
    combined = "\n".join(source.read_text(encoding="utf-8") for source in NVFLARE_DIR.rglob("*.py"))
    assert "local_files_only=True" in combined


def test_nvflare_example_attribution() -> None:
    readme = (NVFLARE_DIR / "README.md").read_text(encoding="utf-8")
    assert "hello-pt" in readme
    assert "hello-huggingface" in readme
    assert "2.9.2" in readme
    for source in NVFLARE_DIR.rglob("*.py"):
        text = source.read_text(encoding="utf-8")
        assert "hello-pt" in text, source.name
        assert "hello-huggingface" in text, source.name
        assert "2.9.2" in text, source.name


def test_nvflare_example_config_defaults() -> None:
    config = _import_example_module("config")
    assert config.DEFAULT_CONFIG == {
        "num-clients": 2,
        "num-rounds": 5,
        "model-name": "prajjwal1/bert-tiny",
        "model-revision": "main",
        "dataset-name": "stanfordnlp/imdb",
        "dataset-revision": "main",
        "local-epochs": 1,
        "batch-size": 32,
        "max-seq-length": 256,
        "num-labels": 2,
        "gpu-config": "",
        "workspace-root": "/tmp/nvflare/simulation",
        "launch-external-process": False,
        "push-to-hub": False,
        "checkpoint-repo": "",
        "run-title": "NVIDIA FLARE quickstart-ds-hub",
        "run-organization": "",
    }


def test_nvflare_job_help_runs_without_ml_dependencies() -> None:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(NVFLARE_DIR / "job.py"), "--help"],
        cwd=NVFLARE_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    for flag in ("--num-clients", "--num-rounds", "--push-to-hub", "--export", "--export-dir"):
        assert flag in result.stdout, flag


# ---------------------------------------------------------------------------
# Pure reporting helpers (fake reporters, no NVFlare required)
# ---------------------------------------------------------------------------


def test_nvflare_metric_row_reads_validation_keys_and_fallbacks() -> None:
    reporting = _import_example_module("reporting")
    row = reporting.build_metric_row(
        {"train_loss": 1.2, "train_accuracy": 0.6},
        {"val_loss": 0.8, "val_accuracy": 0.7, "loss": 99.0, "accuracy": 0.01, "num-examples": 9},
    )
    assert row == {
        "train_loss": 1.2,
        "train_accuracy": 0.6,
        "val_loss": 0.8,
        "val_accuracy": 0.7,
    }
    fallback = reporting.build_metric_row(None, {"loss": 0.5, "accuracy": 0.9})
    assert fallback == {"val_loss": 0.5, "val_accuracy": 0.9}
    assert reporting.build_metric_row(None, {"loss": float("nan")}) == {}


def test_nvflare_step_metrics_parse_and_aggregate() -> None:
    reporting = _import_example_module("reporting")
    payload_a = json.dumps(
        [
            {"step": 2, "train_loss": 1.5, "train_accuracy": 0.5},
            {"step": 1, "train_loss": 2.0, "train_accuracy": 0.25},
        ]
    )
    payload_b = [
        {"step": 1, "train_loss": 1.0},
        {"step": 2, "train_loss": 2.5, "train_accuracy": 0.75},
    ]
    assert reporting.parse_step_rows("not json") == []
    assert reporting.parse_step_rows({"step": 1}) == []
    assert reporting.aggregate_step_metrics([payload_a, payload_b]) == [
        {"step": 1, "train_accuracy": 0.25, "train_loss": 1.5},
        {"step": 2, "train_accuracy": 0.625, "train_loss": 2.0},
    ]


def test_nvflare_site_payloads_validate_merge_and_skip() -> None:
    reporting = _import_example_module("reporting")
    records = [
        {
            "client-id": "site-1",
            "metrics": {
                "train_loss": 1.0,
                "train_accuracy": 0.5,
                "val_loss": 0.9,
                "val_accuracy": 0.6,
            },
            "step-metrics": json.dumps(
                [{"step": 1, "train_loss": 1.0}, {"step": 2, "train_loss": 0.8}]
            ),
            "weight": 9,
        },
        {
            "client-id": "site-2",
            "metrics": {"val_loss": 0.4, "val_accuracy": 0.8},
            "step-metrics": None,
        },
        {
            "client-id": "../../etc",
            "metrics": {"val_loss": 0.1},
            "step-metrics": json.dumps([{"step": 1, "train_loss": 0.1}]),
        },
        {
            "client-id": "SITE-1",
            "metrics": {"val_loss": 0.7},
            "step-metrics": json.dumps([{"step": 1, "train_accuracy": 0.6}]),
            "weight": 4,
        },
    ]
    payloads = reporting.collect_site_payloads(records)
    assert [payload["client-id"] for payload in payloads] == ["site-1", "site-2"]
    site_one, site_two = payloads
    assert site_one["step-rows"] == [
        {"step": 1, "train_loss": 1.0, "train_accuracy": 0.6},
        {"step": 2, "train_loss": 0.8},
    ]
    assert site_one["train-row"] == {"train_loss": 1.0, "train_accuracy": 0.5}
    assert site_one["eval-row"] == {"val_loss": 0.7, "val_accuracy": 0.6}
    assert site_one["weight"] == 4.0
    assert site_two["step-rows"] == []
    assert site_two["train-row"] == {}
    assert site_two["eval-row"] == {"val_loss": 0.4, "val_accuracy": 0.8}

    node_entries = reporting.build_node_payloads(records)
    assert node_entries == [
        {"client-id": "site-1", "step": 1, "row": {"train_loss": 1.0, "train_accuracy": 0.6}},
        {"client-id": "site-1", "step": 2, "row": {"train_loss": 0.8}},
        {"client-id": "site-1", "step": 2, "row": {"val_loss": 0.7, "val_accuracy": 0.6}},
        {"client-id": "site-2", "step": 1, "row": {"val_loss": 0.4, "val_accuracy": 0.8}},
    ]


class _RecordingReporter:
    def __init__(self) -> None:
        self.logged: list[tuple[dict[str, float], dict[str, Any]]] = []
        self.node_logged: list[tuple[str, dict[str, float], dict[str, Any]]] = []
        self.saved: list[dict[str, Any]] = []
        self.upload: Any = SimpleNamespace(repo_id="team/repo", label="round-0001")

    def begin(self) -> None:
        pass

    def log(self, row: dict[str, float], **kwargs: Any) -> None:
        self.logged.append((row, kwargs))

    def log_node(self, node_id: str, row: dict[str, float], **kwargs: Any) -> None:
        self.node_logged.append((node_id, row, kwargs))

    def save(self, files: Path, **kwargs: Any) -> Any:
        saved = {"files": sorted(path.name for path in Path(files).iterdir())}
        saved.update(kwargs)
        self.saved.append(saved)
        return self.upload


def test_nvflare_report_round_logs_root_nodes_and_checkpoint() -> None:
    reporting = _import_example_module("reporting")
    reporter = _RecordingReporter()
    records = [
        {
            "client-id": "site-1",
            "metrics": {
                "train_loss": 1.0,
                "train_accuracy": 0.5,
                "val_loss": 0.9,
                "val_accuracy": 0.6,
            },
            "step-metrics": json.dumps(
                [{"step": 1, "train_loss": 1.0}, {"step": 2, "train_loss": 0.8}]
            ),
        },
        {
            "client-id": "site-2",
            "metrics": {
                "train_loss": 2.0,
                "train_accuracy": 0.5,
                "val_loss": 0.5,
                "val_accuracy": 0.8,
            },
            "step-metrics": json.dumps([{"step": 1, "train_loss": 2.0}]),
        },
    ]

    def write_checkpoint(directory: Path) -> None:
        (directory / "model.pt").write_text("weights", encoding="utf-8")
        (directory / "config.json").write_text("{}", encoding="utf-8")

    reporting.report_round(
        reporter,
        1,
        {"val_loss": 0.7, "val_accuracy": 0.7, "train_loss": 1.5, "train_accuracy": 0.5},
        records,
        write_checkpoint=write_checkpoint,
        flare_round=0,
    )
    assert reporter.logged == [
        ({"train_loss": 1.5}, {"step": 1, "epoch": 1}),
        ({"train_loss": 0.8}, {"step": 2, "epoch": 1}),
        ({"val_loss": 0.7, "val_accuracy": 0.7}, {"step": 2, "epoch": 1}),
    ]
    assert reporter.node_logged == [
        ("site-1", {"train_loss": 1.0}, {"step": 1, "epoch": 1}),
        ("site-1", {"train_loss": 0.8}, {"step": 2, "epoch": 1}),
        ("site-1", {"val_loss": 0.9, "val_accuracy": 0.6}, {"step": 2, "epoch": 1}),
        ("site-2", {"train_loss": 2.0}, {"step": 1, "epoch": 1}),
        ("site-2", {"val_loss": 0.5, "val_accuracy": 0.8}, {"step": 1, "epoch": 1}),
    ]
    assert reporter.saved == [
        {
            "files": ["config.json", "model.pt"],
            "round": 1,
            "step": 2,
            "config": {"flare_round": 0},
        }
    ]


def test_nvflare_report_round_falls_back_without_step_metrics() -> None:
    reporting = _import_example_module("reporting")
    reporter = _RecordingReporter()
    reporting.report_round(
        reporter,
        2,
        {"train_loss": 1.0, "train_accuracy": 0.5, "val_loss": 0.6, "val_accuracy": 0.75},
        [
            {
                "client-id": "site-1",
                "metrics": {"train_loss": 1.0, "val_loss": 0.6},
                "step-metrics": None,
            }
        ],
        write_checkpoint=lambda directory: (directory / "model.pt").write_text(
            "w", encoding="utf-8"
        ),
        flare_round=1,
    )
    assert reporter.logged == [
        (
            {"train_loss": 1.0, "train_accuracy": 0.5, "val_loss": 0.6, "val_accuracy": 0.75},
            {"step": 1, "epoch": 2},
        )
    ]
    assert reporter.node_logged == [
        ("site-1", {"train_loss": 1.0, "val_loss": 0.6}, {"step": 1, "epoch": 2})
    ]
    assert reporter.saved == [
        {
            "files": ["model.pt"],
            "round": 2,
            "step": 1,
            "config": {"flare_round": 1},
        }
    ]


def test_nvflare_create_reporting_uses_defaults_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reporting = _import_example_module("reporting")
    created: list[dict[str, Any]] = []

    class FakeApi:
        def __enter__(self):
            return self

        def __exit__(self, *exc: object) -> bool:
            return False

        def create_training_run(self, **kwargs: Any):
            created.append(kwargs)
            return SimpleNamespace(id="run-1", namespace="team")

    class FakeReporter:
        def __init__(self, api: Any, **kwargs: Any) -> None:
            self.api = api
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *exc: object) -> bool:
            return False

    monkeypatch.setattr(reporting, "DualStateApi", FakeApi)
    monkeypatch.setattr(reporting, "CheckpointReporter", FakeReporter)
    metadata = {"integration": "nvflare", "example": "quickstart-ds-hub-nvflare"}
    with ExitStack() as stack:
        run, reporter, repo_id = reporting.create_reporting(
            stack,
            {
                "run-title": "",
                "checkpoint-repo": "",
                "run-organization": "",
                "model-name": "prajjwal1/bert-tiny",
            },
            base_model={"namespace": "prajjwal1", "name": "bert-tiny", "revision": "main"},
            datasets=[{"namespace": "stanfordnlp", "name": "imdb", "revision": "main"}],
            metadata=metadata,
        )
    assert run.id == "run-1"
    assert repo_id == "team/example-quickstart-ds-hub-nvflare"
    assert created[0]["title"] == reporting.DEFAULT_TITLE
    assert created[0]["mode"] == "simulation"
    assert created[0]["framework"] == "federated"
    assert created[0]["metadata"] == metadata
    assert reporter.kwargs["primary_metric"] == "val_accuracy"
    assert reporter.kwargs["metric_meta"] == reporting.METRIC_META
    assert reporter.kwargs["fail_on_error"] is True
    assert reporter.kwargs["config"]["model-name"] == "prajjwal1/bert-tiny"


def test_nvflare_create_reporting_requires_authentication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reporting = _import_example_module("reporting")

    class FakeApi:
        def __enter__(self):
            return self

        def __exit__(self, *exc: object) -> bool:
            return False

        def create_training_run(self, **kwargs: Any):
            raise reporting.AuthError("unauthorized")

    monkeypatch.setattr(reporting, "DualStateApi", FakeApi)
    with ExitStack() as stack, pytest.raises(RuntimeError, match="ds_hub auth login"):
        reporting.create_reporting(
            stack,
            {},
            base_model={"namespace": "a", "name": "b", "revision": "main"},
            datasets=[],
            metadata={},
        )


def test_nvflare_repo_helpers() -> None:
    reporting = _import_example_module("reporting")
    assert reporting.config_bool(None) is False
    assert reporting.config_bool("true") is True
    assert reporting.config_bool(1) is True
    assert reporting.validate_repo_id(" ns/name ") == "ns/name"
    with pytest.raises(ValueError):
        reporting.validate_repo_id("bad")
    with pytest.raises(ValueError):
        reporting.validate_repo_id("", key="model-name")
    assert reporting.repo_ref("ns/name", "", key="model-name") == {
        "namespace": "ns",
        "name": "name",
        "revision": "main",
    }


# ---------------------------------------------------------------------------
# Dependency-gated tests
# ---------------------------------------------------------------------------


def _write_tiny_tokenizer(model_dir: Path) -> int:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    model_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "good": 4,
        "bad": 5,
        "movie": 6,
    }
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    fast.save_pretrained(model_dir)
    return len(vocab)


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


def _run_simulation(tmp_path: Path, rounds: int) -> subprocess.CompletedProcess[str]:
    model_dir = tmp_path / "model"
    dataset_dir = tmp_path / "dataset"
    vocab_size = _write_tiny_tokenizer(model_dir)
    _write_tiny_sequence_classifier(model_dir, vocab_size)
    _write_quickstart_dataset(dataset_dir)

    patch_dir = tmp_path / "patch"
    patch_dir.mkdir()
    (patch_dir / "sitecustomize.py").write_text(
        "\n".join(
            [
                "import os",
                "import dualstate_hub",
                "def _fake(repo_id, **kwargs):",
                "    key = 'DSHUB_TEST_%s_DIR' % kwargs.get('repo_type', 'model').upper()",
                "    return os.environ[key]",
                "dualstate_hub.snapshot_download = _fake",
            ]
        ),
        encoding="utf-8",
    )
    workspace_root = tmp_path / "workspace"
    env = dict(os.environ)
    env.pop("DS_HUB_TOKEN", None)
    env.update(
        {
            "DSHUB_TEST_MODEL_DIR": str(model_dir),
            "DSHUB_TEST_DATASET_DIR": str(dataset_dir),
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": os.pathsep.join(
                filter(
                    None,
                    [str(patch_dir), str(ROOT / "src"), str(NVFLARE_DIR), env.get("PYTHONPATH")],
                )
            ),
        }
    )
    return subprocess.run(
        [
            sys.executable,
            str(NVFLARE_DIR / "job.py"),
            "--num-clients",
            "2",
            "--num-rounds",
            str(rounds),
            "--batch-size",
            "4",
            "--max-seq-length",
            "16",
            "--workspace-root",
            str(workspace_root),
        ],
        cwd=NVFLARE_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_nvflare_simulation_smoke(tmp_path: Path) -> None:
    pytest.importorskip("nvflare")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")

    result = _run_simulation(tmp_path, rounds=1)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert "FINISHED:COMPLETED" in result.stdout

    simulate_job = tmp_path / "workspace" / "quickstart-ds-hub-nvflare" / "server" / "simulate_job"
    assert (simulate_job / "app_server" / "FL_global_model.pt").is_file()
    round_metrics = simulate_job / "metrics" / "round_metrics.jsonl"
    assert round_metrics.is_file()
    lines = [
        json.loads(line) for line in round_metrics.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(lines) == 1
    payload = lines[0]
    assert payload["round"] == 0
    metric_names = {entry["name"] for entry in payload["aggregated_metrics"]}
    assert metric_names == {"train_loss", "train_accuracy", "val_loss", "val_accuracy"}
    assert sorted(site["name"] for site in payload["sites"]) == ["site-1", "site-2"]
    assert all(site["weight"] == 9.0 for site in payload["sites"])
    summary = json.loads(
        (simulate_job / "metrics" / "metrics_summary.json").read_text(encoding="utf-8")
    )
    assert summary["final_round"] == 0
    assert summary["round_metrics_file"] == "round_metrics.jsonl"
    assert "key_metric" not in summary


def test_nvflare_simulation_two_rounds_writes_best_model(tmp_path: Path) -> None:
    pytest.importorskip("nvflare")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")

    result = _run_simulation(tmp_path, rounds=2)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert "FINISHED:COMPLETED" in result.stdout
    simulate_job = tmp_path / "workspace" / "quickstart-ds-hub-nvflare" / "server" / "simulate_job"
    app_server = simulate_job / "app_server"
    assert (app_server / "FL_global_model.pt").is_file()
    assert (app_server / "best_FL_global_model.pt").is_file()
    lines = [
        json.loads(line)
        for line in (simulate_job / "metrics" / "round_metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    assert [line["round"] for line in lines] == [0, 1]
    summary = json.loads(
        (simulate_job / "metrics" / "metrics_summary.json").read_text(encoding="utf-8")
    )
    assert summary["final_round"] == 1
    assert summary["key_metric"]["name"] == "val_accuracy"
    assert summary["best_round"] == 1


def test_nvflare_persistor_reports_events_and_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("nvflare")
    torch = pytest.importorskip("torch")
    from nvflare.apis.event_type import EventType
    from nvflare.apis.fl_context import FLContext
    from nvflare.app_common.abstract.fl_model import FLModel
    from nvflare.app_common.abstract.model import make_model_learnable
    from nvflare.app_common.app_constant import AppConstants
    from nvflare.app_common.app_event_type import AppEventType
    from nvflare.app_common.utils.fl_model_utils import FLModelUtils
    from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor
    from nvflare.app_opt.pt.model_persistence_format_manager import PTModelPersistenceFormatManager

    persistor_module = _import_example_module("persistor")

    class FakeConfig:
        def save_pretrained(self, directory: Path) -> None:
            (Path(directory) / "config.json").write_text('{"model_type": "bert"}', encoding="utf-8")

    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2))
            self.config = FakeConfig()

    class FakeReporter:
        def __init__(self) -> None:
            self.logged: list[tuple[dict[str, float], dict[str, Any]]] = []
            self.node_logged: list[tuple[str, dict[str, float], dict[str, Any]]] = []
            self.saves: list[dict[str, Any]] = []
            self.finished = False

        def __enter__(self):
            return self

        def __exit__(self, *exc: object) -> bool:
            self.finished = True
            return False

        def begin(self) -> None:
            pass

        def log(self, row: dict[str, float], **kwargs: Any) -> None:
            self.logged.append((row, kwargs))

        def log_node(self, node_id: str, row: dict[str, float], **kwargs: Any) -> None:
            self.node_logged.append((node_id, row, kwargs))

        def save(self, files: Path, **kwargs: Any) -> Any:
            self.saves.append({"names": sorted(p.name for p in Path(files).iterdir()), **kwargs})
            return SimpleNamespace(repo_id="team/repo", label="round-0001")

    reporter = FakeReporter()
    created: dict[str, Any] = {}

    def fake_create_reporting(stack: ExitStack, config: dict[str, Any], **kwargs: Any) -> Any:
        created["config"] = config
        created["kwargs"] = kwargs
        stack.enter_context(reporter)
        return SimpleNamespace(id="run-1"), reporter, "team/repo"

    monkeypatch.setattr(persistor_module, "create_reporting", fake_create_reporting)
    monkeypatch.setattr(PTFileModelPersistor, "handle_event", lambda self, event, ctx: None)

    persistor = persistor_module.HubPTFileModelPersistor(
        model={"path": "quickstart_ds_hub_nvflare.task.SequenceClassifier", "args": {}},
        allow_numpy_conversion=False,
        run_title="NVIDIA FLARE quickstart-ds-hub",
        checkpoint_repo="",
        run_organization="",
        num_rounds=2,
        run_config={
            "model-name": "prajjwal1/bert-tiny",
            "model-revision": "main",
            "dataset-name": "stanfordnlp/imdb",
            "dataset-revision": "rev1",
        },
    )
    persistor.handle_event(EventType.START_RUN, FLContext())
    assert created["kwargs"]["metadata"] == {
        "integration": "nvflare",
        "example": "quickstart-ds-hub-nvflare",
        "rounds": 2,
        "primary_metric": "val_accuracy",
    }
    assert created["kwargs"]["base_model"] == {
        "namespace": "prajjwal1",
        "name": "bert-tiny",
        "revision": "main",
    }
    assert created["kwargs"]["datasets"] == [
        {"namespace": "stanfordnlp", "name": "imdb", "revision": "rev1"}
    ]

    persistor.model = TinyModel()
    persistor.persistence_manager = PTModelPersistenceFormatManager(
        {name: value.detach().clone() for name, value in persistor.model.state_dict().items()},
        allow_numpy_conversion=False,
    )
    persistor._ckpt_save_path = str(tmp_path / "FL_global_model.pt")

    contribution = FLModelUtils.to_shareable(
        FLModel(
            params={"weight": torch.ones(2)},
            metrics={
                "train_loss": 1.0,
                "train_accuracy": 0.5,
                "val_loss": 0.9,
                "val_accuracy": 0.6,
            },
            meta={
                "client-id": "site-1",
                "step-metrics": json.dumps([{"step": 1, "train_loss": 1.0}]),
                "NUM_STEPS_CURRENT_ROUND": 12,
            },
            current_round=0,
        )
    )
    accept_ctx = FLContext()
    accept_ctx.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=False)
    accept_ctx.set_prop(AppConstants.TRAINING_RESULT, contribution, private=True, sticky=False)
    accept_ctx.set_prop(AppConstants.AGGREGATION_ACCEPTED, True, private=True, sticky=False)
    persistor.handle_event(AppEventType.AFTER_CONTRIBUTION_ACCEPT, accept_ctx)

    aggregate = FLModel(
        params={},
        metrics={"train_loss": 0.8, "train_accuracy": 0.5, "val_loss": 0.5, "val_accuracy": 0.75},
        current_round=0,
    )
    aggregate_ctx = FLContext()
    aggregate_ctx.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=False)
    aggregate_ctx.set_prop(AppConstants.AGGREGATION_RESULT, aggregate, private=True, sticky=False)
    persistor.handle_event(AppEventType.AFTER_AGGREGATION, aggregate_ctx)

    save_ctx = FLContext()
    save_ctx.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=False)
    persistor.save_model(make_model_learnable({"weight": torch.tensor([3.0, 4.0])}, {}), save_ctx)
    assert reporter.logged == [
        ({"train_loss": 1.0}, {"step": 1, "epoch": 1}),
        ({"val_loss": 0.5, "val_accuracy": 0.75}, {"step": 1, "epoch": 1}),
    ]
    assert reporter.node_logged == [
        ("site-1", {"train_loss": 1.0}, {"step": 1, "epoch": 1}),
        ("site-1", {"val_loss": 0.9, "val_accuracy": 0.6}, {"step": 1, "epoch": 1}),
    ]
    assert reporter.saves == [
        {"names": ["config.json", "model.pt"], "round": 1, "step": 1, "config": {"flare_round": 0}}
    ]
    assert "Pushed round 1 checkpoint to team/repo (round-0001)" in capsys.readouterr().out

    saved = torch.load(persistor._ckpt_save_path, weights_only=True)
    assert torch.allclose(saved["model"]["weight"], torch.tensor([3.0, 4.0]))

    persistor.handle_event(EventType.END_RUN, FLContext())
    assert reporter.finished

    # A save without CURRENT_ROUND is skipped rather than mislabelled.
    persistor.handle_event(EventType.START_RUN, FLContext())
    persistor.handle_event(
        AppEventType.AFTER_CONTRIBUTION_ACCEPT,
        accept_ctx,
    )
    persistor.save_model(
        make_model_learnable({"weight": torch.tensor([1.0, 1.0])}, {}), FLContext()
    )
    assert len(reporter.saves) == 1


def test_nvflare_persistor_skips_hub_when_context_aborted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("nvflare")
    pytest.importorskip("torch")
    from nvflare.apis.event_type import EventType
    from nvflare.apis.fl_constant import FLContextKey
    from nvflare.apis.fl_context import FLContext
    from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor

    persistor_module = _import_example_module("persistor")
    called: list[bool] = []
    monkeypatch.setattr(
        persistor_module,
        "create_reporting",
        lambda *args, **kwargs: called.append(True),
    )
    monkeypatch.setattr(PTFileModelPersistor, "handle_event", lambda self, event, ctx: None)
    persistor = persistor_module.HubPTFileModelPersistor(
        model={"path": "a.b", "args": {}},
        run_config={"model-name": "ns/model", "dataset-name": "ns/dataset"},
    )
    ctx = FLContext()
    ctx.set_prop(FLContextKey.FATAL_SYSTEM_ERROR, True, private=True, sticky=False)
    persistor.handle_event(EventType.START_RUN, ctx)
    assert called == []


def test_nvflare_persistor_panics_when_create_reporting_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("nvflare")
    pytest.importorskip("torch")
    from nvflare.apis.event_type import EventType
    from nvflare.apis.fl_context import FLContext
    from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor

    persistor_module = _import_example_module("persistor")

    def failing_create_reporting(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("DualState Hub authentication is required")

    monkeypatch.setattr(persistor_module, "create_reporting", failing_create_reporting)
    monkeypatch.setattr(PTFileModelPersistor, "handle_event", lambda self, event, ctx: None)
    persistor = persistor_module.HubPTFileModelPersistor(
        model={"path": "a.b", "args": {}},
        run_config={"model-name": "ns/model", "dataset-name": "ns/dataset"},
    )
    panics: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        persistor,
        "system_panic",
        lambda reason, fl_ctx: panics.append((reason, fl_ctx)),
    )
    ctx = FLContext()
    persistor.handle_event(EventType.START_RUN, ctx)
    assert panics == [("DualState Hub authentication is required", ctx)]
    assert persistor._reporter is None
    assert persistor._exit_stack is None


def test_nvflare_persistor_ignores_rejected_contribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("nvflare")
    torch = pytest.importorskip("torch")
    from nvflare.apis.fl_context import FLContext
    from nvflare.app_common.abstract.fl_model import FLModel
    from nvflare.app_common.app_constant import AppConstants
    from nvflare.app_common.app_event_type import AppEventType
    from nvflare.app_common.utils.fl_model_utils import FLModelUtils
    from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor

    persistor_module = _import_example_module("persistor")
    monkeypatch.setattr(PTFileModelPersistor, "handle_event", lambda self, event, ctx: None)
    persistor = persistor_module.HubPTFileModelPersistor(
        model={"path": "a.b", "args": {}},
        run_config={"model-name": "ns/model", "dataset-name": "ns/dataset"},
    )
    shareable = FLModelUtils.to_shareable(
        FLModel(
            params={"weight": torch.ones(2)},
            metrics={"val_loss": 0.5},
            meta={"client-id": "site-1", "step-metrics": json.dumps([{"step": 1}])},
            current_round=0,
        )
    )
    ctx = FLContext()
    ctx.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=False)
    ctx.set_prop(AppConstants.TRAINING_RESULT, shareable, private=True, sticky=False)
    ctx.set_prop(AppConstants.AGGREGATION_ACCEPTED, False, private=True, sticky=False)
    persistor.handle_event(AppEventType.AFTER_CONTRIBUTION_ACCEPT, ctx)
    assert persistor._site_records == {}


def test_nvflare_partition_id_from_site_name() -> None:
    pytest.importorskip("nvflare")
    pytest.importorskip("torch")
    client = _import_example_module("client")
    assert client.partition_id_from_site_name("site-1", 2) == 0
    assert client.partition_id_from_site_name("site-2", 2) == 1
    for name, partitions in (("site-0", 2), ("site-3", 2), ("worker-a", 2)):
        with pytest.raises(ValueError, match="site-<n>"):
            client.partition_id_from_site_name(name, partitions)


def test_nvflare_ensure_contiguous_normalizes_params_and_buffers() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    task = _import_example_module("task")

    base = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(base.t())
            self.register_buffer("buffer", base.t())

    model = Tiny()
    assert not model.weight.is_contiguous()
    assert not model.buffer.is_contiguous()
    expected_weight = model.weight.detach().clone()
    expected_buffer = model.buffer.clone()

    task._ensure_contiguous(model)

    assert model.weight.is_contiguous()
    assert model.buffer.is_contiguous()
    assert torch.equal(model.weight.detach(), expected_weight)
    assert torch.equal(model.buffer, expected_buffer)
    assert all(value.is_contiguous() for value in model.state_dict().values())


def test_nvflare_job_module_imports_from_another_directory(tmp_path: Path) -> None:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    script = (
        "import importlib.util\n"
        f"path = {str(NVFLARE_DIR / 'job.py')!r}\n"
        "spec = importlib.util.spec_from_file_location('nvflare_job', path)\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "print(module.PACKAGE_DIR.name)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert result.stdout.strip() == PACKAGE


def test_nvflare_export_from_another_cwd(tmp_path: Path) -> None:
    pytest.importorskip("nvflare")
    env = dict(os.environ)
    env.pop("DS_HUB_TOKEN", None)
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [
            sys.executable,
            str(NVFLARE_DIR / "job.py"),
            "--export",
            "--export-dir",
            "./rel_job",
            "--push-to-hub",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    job_dir = tmp_path / "rel_job" / "quickstart-ds-hub-nvflare"
    assert job_dir.is_dir()
    assert not (NVFLARE_DIR / "rel_job").exists()

    custom = job_dir / "app" / "custom" / PACKAGE
    bundled = sorted(path.name for path in custom.iterdir())
    assert bundled == [
        "__init__.py",
        "client.py",
        "config.py",
        "persistor.py",
        "reporting.py",
        "task.py",
    ]
    assert not list(job_dir.rglob("__pycache__"))

    configs = job_dir / "app" / "config"
    client_config = json.loads((configs / "config_fed_client.json").read_text(encoding="utf-8"))
    executor_args = client_config["executors"][0]["executor"]["args"]
    assert executor_args["task_script_path"] == f"{PACKAGE}/client.py"

    server_config = json.loads((configs / "config_fed_server.json").read_text(encoding="utf-8"))
    persistor = next(
        component for component in server_config["components"] if component["id"] == "persistor"
    )
    assert persistor["path"] == f"{PACKAGE}.persistor.HubPTFileModelPersistor"
    assert persistor["args"]["allow_numpy_conversion"] is False
