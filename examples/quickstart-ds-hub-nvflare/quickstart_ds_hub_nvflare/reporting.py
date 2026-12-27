"""Optional DualState Hub run, metrics, and checkpoint reporting.

Adapted from NVIDIA FLARE 2.9.2 examples/hello-world/hello-pt and
examples/hello-world/hello-huggingface (Apache-2.0):
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-pt
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-huggingface

Pure, NVFlare-free helpers: the server-side persistor feeds captured NVFlare
events into these functions, and unit tests exercise them with fake reporters.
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

from dualstate_hub import (
    AnonymousDownloadError,
    AuthError,
    CheckpointManifestError,
    DualStateApi,
    DualStateHubError,
)
from dualstate_hub.checkpoint import validate_node_id
from dualstate_hub.training import CheckpointReporter

DEFAULT_TITLE = "NVIDIA FLARE quickstart-ds-hub"
DEFAULT_CHECKPOINT_REPO = "example-quickstart-ds-hub-nvflare"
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
    if not isinstance(record, Mapping):
        return None
    try:
        value = record[key]
    except (KeyError, TypeError):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number):
            return number
    return None


def _positive_step(value: Any, default: int | None = None) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    number = float(value)
    if not math.isfinite(number):
        return default
    step = int(number)
    return step if step > 0 else default


def build_metric_row(train_metrics: Any, eval_metrics: Any) -> dict[str, float]:
    row: dict[str, float] = {}
    for key in ("train_loss", "train_accuracy"):
        value = metric_value(train_metrics, key)
        if value is not None:
            row[key] = value
    for target, candidates in (
        ("val_loss", ("val_loss", "loss")),
        ("val_accuracy", ("val_accuracy", "accuracy")),
    ):
        for key in candidates:
            value = metric_value(eval_metrics, key)
            if value is not None:
                row[target] = value
                break
    return row


def parse_step_rows(payload: Any) -> list[dict[str, float]]:
    """Parse a ``step-metrics`` payload into sorted, step-keyed scalar rows."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return []
    if not isinstance(payload, list):
        return []
    by_step: dict[int, dict[str, float]] = {}
    for index, raw in enumerate(payload, start=1):
        if not isinstance(raw, Mapping):
            continue
        step = _positive_step(raw.get("step"), index) or index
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


def aggregate_step_metrics(payloads: Iterable[Any]) -> list[dict[str, float]]:
    """Collect and average per-step site metrics by local step."""
    per_step: dict[int, list[dict[str, float]]] = {}
    for payload in payloads:
        for step_row in parse_step_rows(payload):
            step = int(step_row["step"])
            scalars = {name: value for name, value in step_row.items() if name != "step"}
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


def collect_site_payloads(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate and merge raw per-site round records into node payloads."""
    nodes: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            continue
        raw_id = record.get(CLIENT_ID_KEY)
        if not isinstance(raw_id, str):
            continue
        try:
            client_id = validate_node_id(raw_id)
        except CheckpointManifestError:
            continue
        key = client_id.lower()
        entry = nodes.get(key)
        if entry is None:
            entry = {
                "client-id": client_id,
                "steps": {},
                "train-row": {},
                "eval-row": {},
                "weight": None,
            }
            nodes[key] = entry
        for row in parse_step_rows(record.get(STEP_METRICS_KEY)):
            step = int(row["step"])
            scalars = {name: value for name, value in row.items() if name != "step"}
            if scalars:
                entry["steps"].setdefault(step, {}).update(scalars)
        metrics = record.get("metrics")
        train_row = build_metric_row(metrics, None)
        if train_row:
            entry["train-row"].update(train_row)
        eval_row = build_metric_row(None, metrics)
        if eval_row:
            entry["eval-row"].update(eval_row)
        weight = metric_value(record, "weight")
        if weight is not None:
            entry["weight"] = weight
    return [
        {
            "client-id": entry["client-id"],
            "step-rows": [
                {"step": step, **dict(scalars)} for step, scalars in sorted(entry["steps"].items())
            ],
            "train-row": dict(entry["train-row"]),
            "eval-row": dict(entry["eval-row"]),
            "weight": entry["weight"],
        }
        for entry in nodes.values()
    ]


def build_node_payloads(
    records: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build the per-node ``log_node`` calls for one round."""
    entries: list[dict[str, Any]] = []
    for payload in collect_site_payloads(records):
        client_id = payload["client-id"]
        node_steps = payload["step-rows"]
        node_eval = payload["eval-row"]
        if node_steps:
            for row in node_steps:
                step = int(row["step"])
                scalars = {name: value for name, value in row.items() if name != "step"}
                if scalars:
                    entries.append({"client-id": client_id, "step": step, "row": scalars})
            if node_eval:
                entries.append(
                    {
                        "client-id": client_id,
                        "step": int(node_steps[-1]["step"]),
                        "row": dict(node_eval),
                    }
                )
        else:
            row = dict(payload["train-row"])
            row.update(node_eval)
            if row:
                entries.append({"client-id": client_id, "step": 1, "row": row})
    return entries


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
    reporter: Any,
    hub_round: int,
    aggregate_metrics: Any,
    site_records: Iterable[Mapping[str, Any]],
    *,
    write_checkpoint: Callable[[Path], None],
    flare_round: int | None = None,
) -> None:
    records = [record for record in site_records if isinstance(record, Mapping)]
    reporter.begin()

    step_rows = aggregate_step_metrics([record.get(STEP_METRICS_KEY) for record in records])
    steps: list[int] = []
    for row in step_rows:
        step = int(row["step"])
        scalars = {name: value for name, value in row.items() if name != "step"}
        if scalars:
            reporter.log(scalars, step=step, epoch=hub_round)
            steps.append(step)
    if steps:
        save_step = max(steps)
        eval_row = build_metric_row(None, aggregate_metrics)
        if eval_row:
            reporter.log(eval_row, step=save_step, epoch=hub_round)
    else:
        row = build_metric_row(aggregate_metrics, aggregate_metrics)
        if row:
            reporter.log(row, step=1, epoch=hub_round)
        save_step = 1

    for entry in build_node_payloads(records):
        reporter.log_node(entry["client-id"], entry["row"], step=entry["step"], epoch=hub_round)

    temp_dir = Path(tempfile.mkdtemp(prefix=f"quickstart-ds-hub-nvflare-round-{hub_round:04d}-"))
    try:
        write_checkpoint(temp_dir)
        save_kwargs: dict[str, Any] = {"files": temp_dir, "round": hub_round, "step": save_step}
        if flare_round is not None:
            save_kwargs["config"] = {"flare_round": flare_round}
        upload = reporter.save(**save_kwargs)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    if upload is not None:
        print(f"Pushed round {hub_round} checkpoint to {upload.repo_id} ({upload.label})")
