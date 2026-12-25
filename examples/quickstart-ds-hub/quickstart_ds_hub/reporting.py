"""Optional DualState Hub run, metrics, and checkpoint reporting.

Adapted from Flower's quickstart-huggingface example:
https://github.com/adap/flower/tree/main/examples/quickstart-huggingface
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from flwr.app import ArrayRecord, Message, MetricRecord
from flwr.serverapp.strategy import FedAvg

from dualstate_hub import (
    AnonymousDownloadError,
    AuthError,
    DualStateApi,
    DualStateHubError,
)
from dualstate_hub.training import CheckpointReporter

DEFAULT_TITLE = "Flower quickstart-ds-hub"
DEFAULT_CHECKPOINT_REPO = "example-quickstart-ds-hub"
PRIMARY_METRIC = "val_accuracy"
METRIC_META = {
    "train_loss": {
        "label": "Training loss",
        "role": "loss",
        "split": "train",
        "direction": "lower",
    },
    "val_loss": {
        "label": "Validation loss",
        "role": "loss",
        "split": "val",
        "direction": "lower",
    },
    "train_accuracy": {
        "label": "Training accuracy",
        "role": "accuracy",
        "split": "train",
        "direction": "higher",
    },
    "val_accuracy": {
        "label": "Validation accuracy",
        "role": "accuracy",
        "split": "val",
        "direction": "higher",
    },
}


def config_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def validate_repo_id(repo_id: str, *, key: str = "checkpoint-repo") -> str:
    repo_id = (repo_id or "").strip()
    if not repo_id:
        raise ValueError(f"{key} is empty. Set it to a namespace/name repository id.")
    parts = repo_id.split("/")
    if len(parts) != 2 or not all(part.strip() for part in parts):
        raise ValueError(f"{key} must be a namespace/name repository id, got {repo_id!r}.")
    return repo_id


def repo_ref(repo_id: str, revision: str, *, key: str) -> dict[str, str]:
    repo_id = validate_repo_id(repo_id, key=key)
    namespace, name = repo_id.split("/", 1)
    return {"namespace": namespace, "name": name, "revision": revision or "main"}


def metric_value(record: Any, key: str) -> float | None:
    if record is None:
        return None
    try:
        value = record[key]
    except (KeyError, TypeError):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def build_metric_row(train_metrics: Any, eval_metrics: Any) -> dict[str, float]:
    row: dict[str, float] = {}
    for key in ("train_loss", "train_accuracy"):
        value = metric_value(train_metrics, key)
        if value is not None:
            row[key] = value
    for source, target in (("loss", "val_loss"), ("accuracy", "val_accuracy")):
        value = metric_value(eval_metrics, source)
        if value is not None:
            row[target] = value
    return row


def create_reporting(
    stack: ExitStack,
    run_config: Mapping[str, Any],
    *,
    base_model: dict[str, str],
    datasets: list[dict[str, str]],
    metadata: dict[str, Any],
) -> tuple[Any, CheckpointReporter, str]:
    explicit_repo = str(run_config.get("checkpoint-repo", "")).strip()
    if explicit_repo:
        validate_repo_id(explicit_repo, key="checkpoint-repo")
    organization = str(run_config.get("run-organization", "")).strip() or None
    api = stack.enter_context(DualStateApi())
    try:
        run = api.create_training_run(
            title=str(run_config.get("run-title") or DEFAULT_TITLE),
            mode="simulation",
            framework="federated",
            organization=organization,
            base_model=base_model,
            datasets=datasets,
            metadata=metadata,
        )
    except (AuthError, AnonymousDownloadError) as exc:
        raise RuntimeError(
            "DualState Hub authentication is required to push run metrics and checkpoints. "
            "Run `ds_hub auth login --token dshub_...` or export DS_HUB_TOKEN, then retry."
        ) from exc
    except DualStateHubError as exc:
        raise RuntimeError(f"Could not create a DualState Hub training run: {exc}") from exc
    repo_id = explicit_repo or f"{run.namespace}/{DEFAULT_CHECKPOINT_REPO}"
    reporter = stack.enter_context(
        CheckpointReporter(
            api,
            run_id=run.id,
            repo=repo_id,
            framework="federated",
            mode="simulation",
            metadata=metadata,
            config=dict(run_config),
            primary_metric=PRIMARY_METRIC,
            metric_meta=METRIC_META,
            fail_on_error=True,
        )
    )
    print(f"DualState Hub run: {run.id} (checkpoint repo: {repo_id})")
    return run, reporter, repo_id


def report_round(
    reporter: CheckpointReporter,
    server_round: int,
    arrays: ArrayRecord,
    train_metrics: Any,
    eval_metrics: Any,
    *,
    write_checkpoint: Callable[[Path, ArrayRecord], None],
) -> None:
    row = build_metric_row(train_metrics, eval_metrics)
    if row:
        reporter.log(row, step=server_round, epoch=server_round)
    temp_dir = Path(tempfile.mkdtemp(prefix=f"quickstart-ds-hub-round-{server_round:04d}-"))
    try:
        write_checkpoint(temp_dir, arrays)
        upload = reporter.save(files=temp_dir, round=server_round)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    if upload is not None:
        print(f"Pushed round {server_round} checkpoint to {upload.repo_id} ({upload.label})")


class ReportingFedAvg(FedAvg):
    """FedAvg variant that reports each aggregated global round."""

    def __init__(
        self,
        *,
        on_round: Callable[[int, ArrayRecord, Any, Any], None],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._on_round = on_round
        self._arrays: ArrayRecord | None = None
        self._train_metrics: MetricRecord | None = None

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        arrays, metrics = super().aggregate_train(server_round, replies)
        if arrays is not None:
            self._arrays = arrays
        self._train_metrics = metrics
        return arrays, metrics

    def aggregate_evaluate(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> MetricRecord | None:
        metrics = super().aggregate_evaluate(server_round, replies)
        if self._on_round is not None and self._arrays is not None:
            self._on_round(server_round, self._arrays, self._train_metrics, metrics)
        return metrics
