"""Optional DualState Hub run, metrics, and checkpoint reporting.

Adapted from Flower's quickstart-huggingface example:
https://github.com/adap/flower/tree/main/examples/quickstart-huggingface
"""

from __future__ import annotations

import json
import math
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
    CheckpointManifestError,
    DualStateApi,
    DualStateHubError,
)
from dualstate_hub.checkpoint import validate_node_id
from dualstate_hub.training import CheckpointReporter

DEFAULT_TITLE = "Flower quickstart-ds-hub"
DEFAULT_CHECKPOINT_REPO = "example-quickstart-ds-hub"
PRIMARY_METRIC = "val_accuracy"
STEP_METRICS_KEY = "step-metrics"
CLIENT_ID_KEY = "client-id"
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


def client_id_from_reply(reply: Any) -> str | None:
    """Return a validated per-client node id, or ``None`` when absent or invalid."""
    try:
        raw_id = reply.content["config"][CLIENT_ID_KEY]
    except (KeyError, TypeError, IndexError):
        return None
    if not isinstance(raw_id, str):
        return None
    try:
        return validate_node_id(raw_id)
    except CheckpointManifestError:
        return None


def reply_metrics(reply: Any) -> Any:
    try:
        return reply.content["metrics"]
    except (KeyError, TypeError, IndexError):
        return None


def parse_step_rows(reply: Any) -> list[dict[str, float]]:
    """Parse one reply's ``step-metrics`` payload into step-keyed scalar rows."""
    try:
        payload = reply.content["config"][STEP_METRICS_KEY]
    except (KeyError, TypeError, IndexError):
        return []
    if not isinstance(payload, str):
        return []
    try:
        raw_rows = json.loads(payload)
    except ValueError:
        return []
    if not isinstance(raw_rows, list):
        return []
    by_step: dict[int, dict[str, float]] = {}
    for index, raw in enumerate(raw_rows, start=1):
        if not isinstance(raw, dict):
            continue
        raw_step = raw.get("step")
        if isinstance(raw_step, (int, float)) and not isinstance(raw_step, bool) and raw_step > 0:
            step = int(raw_step)
        else:
            step = index
        scalars: dict[str, float] = {}
        for key, value in raw.items():
            if key in ("step", "epoch"):
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            number = float(value)
            if math.isfinite(number):
                scalars[str(key)] = number
        if scalars:
            by_step.setdefault(step, {}).update(scalars)
    return [{"step": step, **by_step[step]} for step in sorted(by_step)]


def collect_train_nodes(replies: Iterable[Any]) -> dict[str, dict[str, Any]]:
    """Collect each client's train steps and train metrics, merging duplicates."""
    nodes: dict[str, dict[str, Any]] = {}
    for reply in replies:
        client_id = client_id_from_reply(reply)
        if client_id is None:
            continue
        key = client_id.lower()
        entry = nodes.get(key)
        if entry is None:
            entry = {"client-id": client_id, "steps": {}, "train-row": {}}
            nodes[key] = entry
        for row in parse_step_rows(reply):
            step = int(row["step"])
            scalars = {name: value for name, value in row.items() if name != "step"}
            entry["steps"].setdefault(step, {}).update(scalars)
        train_row = build_metric_row(reply_metrics(reply), None)
        if train_row:
            entry["train-row"].update(train_row)
    return nodes


def collect_eval_nodes(replies: Iterable[Any]) -> dict[str, dict[str, Any]]:
    """Collect each client's evaluation metrics, with later duplicate replies winning."""
    nodes: dict[str, dict[str, Any]] = {}
    for reply in replies:
        client_id = client_id_from_reply(reply)
        if client_id is None:
            continue
        eval_row = build_metric_row(None, reply_metrics(reply))
        if not eval_row:
            continue
        key = client_id.lower()
        entry = nodes.get(key)
        if entry is None:
            entry = {"client-id": client_id, "eval-row": {}}
            nodes[key] = entry
        entry["eval-row"].update(eval_row)
    return nodes


def build_node_metrics(
    train_nodes: Mapping[str, Mapping[str, Any]],
    eval_nodes: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Pair per-client train and eval payloads for ``report_round``."""
    payloads: list[dict[str, Any]] = []
    seen: set[str] = set()
    for key, entry in train_nodes.items():
        eval_entry = eval_nodes.get(key, {})
        steps = entry.get("steps", {})
        payloads.append(
            {
                "client-id": entry["client-id"],
                "step-rows": [
                    {"step": step, **dict(scalars)} for step, scalars in sorted(steps.items())
                ],
                "train-row": dict(entry.get("train-row", {})),
                "eval-row": dict(eval_entry.get("eval-row", {})),
            }
        )
        seen.add(key)
    for key, entry in eval_nodes.items():
        if key in seen:
            continue
        payloads.append(
            {
                "client-id": entry["client-id"],
                "step-rows": [],
                "train-row": {},
                "eval-row": dict(entry.get("eval-row", {})),
            }
        )
    return payloads


def _normalise_node_payloads(
    node_metrics: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    nodes: dict[str, dict[str, Any]] = {}
    for payload in node_metrics:
        raw_id = payload.get("client-id")
        if not isinstance(raw_id, str):
            continue
        try:
            client_id = validate_node_id(raw_id)
        except CheckpointManifestError:
            continue
        key = client_id.lower()
        entry = nodes.get(key)
        if entry is None:
            entry = {"client-id": client_id, "steps": {}, "train-row": {}, "eval-row": {}}
            nodes[key] = entry
        for raw_row in payload.get("step-rows", ()):
            if not isinstance(raw_row, Mapping):
                continue
            try:
                step = int(raw_row.get("step"))
            except (TypeError, ValueError):
                continue
            if step <= 0:
                continue
            scalars = {
                str(name): float(value)
                for name, value in raw_row.items()
                if name != "step"
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            }
            if scalars:
                entry["steps"].setdefault(step, {}).update(scalars)
        for field in ("train-row", "eval-row"):
            raw = payload.get(field)
            if not isinstance(raw, Mapping):
                continue
            cleaned = {
                str(name): float(value)
                for name, value in raw.items()
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            }
            if cleaned:
                entry[field].update(cleaned)
    return [
        {
            "client-id": entry["client-id"],
            "step-rows": [
                {"step": step, **dict(scalars)} for step, scalars in sorted(entry["steps"].items())
            ],
            "train-row": entry["train-row"],
            "eval-row": entry["eval-row"],
        }
        for entry in nodes.values()
    ]


def aggregate_step_metrics(replies: Iterable[Message]) -> list[dict[str, float]]:
    """Collect and average per-step client training metrics by local step."""
    per_step: dict[int, list[dict[str, float]]] = {}
    for reply in replies:
        try:
            payload = reply.content["config"][STEP_METRICS_KEY]
        except (KeyError, TypeError):
            continue
        if not isinstance(payload, str):
            continue
        try:
            raw_rows = json.loads(payload)
        except ValueError:
            continue
        if not isinstance(raw_rows, list):
            continue
        for index, raw in enumerate(raw_rows, start=1):
            if not isinstance(raw, dict):
                continue
            raw_step = raw.get("step")
            if (
                isinstance(raw_step, (int, float))
                and not isinstance(raw_step, bool)
                and raw_step > 0
            ):
                step = int(raw_step)
            else:
                step = index
            scalars: dict[str, float] = {}
            for key, value in raw.items():
                if key in ("step", "epoch"):
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                number = float(value)
                if math.isfinite(number):
                    scalars[str(key)] = number
            if scalars:
                per_step.setdefault(step, []).append(scalars)
    rows: list[dict[str, float]] = []
    for step in sorted(per_step):
        entries = per_step[step]
        keys = sorted({key for entry in entries for key in entry})
        row: dict[str, float] = {"step": step}
        for key in keys:
            values = [entry[key] for entry in entries if key in entry]
            row[key] = sum(values) / len(values)
        rows.append(row)
    return rows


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
    step_metrics: Iterable[Mapping[str, float]] = (),
    node_metrics: Iterable[Mapping[str, Any]] = (),
) -> None:
    reporter.begin()
    step_rows = [dict(row) for row in step_metrics]
    steps: list[int] = []
    for index, row in enumerate(step_rows, start=1):
        raw_step = row.get("step", index)
        if isinstance(raw_step, (int, float)) and not isinstance(raw_step, bool) and raw_step > 0:
            step = int(raw_step)
        else:
            step = index
        scalars = {
            str(key): float(value)
            for key, value in row.items()
            if key not in ("step", "epoch")
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        }
        if scalars:
            reporter.log(scalars, step=step, epoch=server_round)
            steps.append(step)
    if steps:
        eval_row = build_metric_row(None, eval_metrics)
        if eval_row:
            reporter.log(eval_row, step=steps[-1], epoch=server_round)
        save_step = steps[-1]
    else:
        row = build_metric_row(train_metrics, eval_metrics)
        if row:
            reporter.log(row, step=1, epoch=server_round)
        save_step = 1
    for payload in _normalise_node_payloads(node_metrics):
        client_id = payload["client-id"]
        node_steps = payload["step-rows"]
        node_eval = payload["eval-row"]
        if node_steps:
            for row in node_steps:
                step = int(row["step"])
                scalars = {key: value for key, value in row.items() if key != "step"}
                if scalars:
                    reporter.log_node(client_id, scalars, step=step, epoch=server_round)
            if node_eval:
                reporter.log_node(
                    client_id,
                    node_eval,
                    step=int(node_steps[-1]["step"]),
                    epoch=server_round,
                )
        else:
            row = dict(payload["train-row"])
            row.update(node_eval)
            if row:
                reporter.log_node(client_id, row, step=1, epoch=server_round)
    temp_dir = Path(tempfile.mkdtemp(prefix=f"quickstart-ds-hub-round-{server_round:04d}-"))
    try:
        write_checkpoint(temp_dir, arrays)
        upload = reporter.save(files=temp_dir, round=server_round, step=save_step)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    if upload is not None:
        print(f"Pushed round {server_round} checkpoint to {upload.repo_id} ({upload.label})")


class ReportingFedAvg(FedAvg):
    """FedAvg variant that reports each aggregated global round."""

    def __init__(
        self,
        *,
        on_round: Callable[[int, ArrayRecord, Any, Any, Any, Any], None],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._on_round = on_round
        self._arrays: ArrayRecord | None = None
        self._train_metrics: MetricRecord | None = None
        self._step_metrics: list[dict[str, float]] = []
        self._train_nodes: dict[str, dict[str, Any]] = {}
        self._eval_nodes: dict[str, dict[str, Any]] = {}

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        reply_list = list(replies)
        step_metrics = aggregate_step_metrics(reply_list)
        arrays, metrics = super().aggregate_train(server_round, reply_list)
        if arrays is not None:
            self._arrays = arrays
        self._train_metrics = metrics
        self._step_metrics = step_metrics
        self._train_nodes = collect_train_nodes(reply_list)
        self._eval_nodes = {}
        return arrays, metrics

    def aggregate_evaluate(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> MetricRecord | None:
        reply_list = list(replies)
        metrics = super().aggregate_evaluate(server_round, reply_list)
        self._eval_nodes = collect_eval_nodes(reply_list)
        if self._on_round is not None and self._arrays is not None:
            self._on_round(
                server_round,
                self._arrays,
                self._step_metrics,
                self._train_metrics,
                metrics,
                build_node_metrics(self._train_nodes, self._eval_nodes),
            )
        return metrics
