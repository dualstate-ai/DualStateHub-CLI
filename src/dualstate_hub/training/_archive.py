"""Provider-agnostic metrics archive builder (the wandb/trackio record, as files)."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, cast

from dualstate_hub._redaction import redact_secrets, redact_text
from dualstate_hub.checkpoint import validate_node_id
from dualstate_hub.errors import CheckpointManifestError

__all__ = [
    "build_metrics_files",
    "build_node_metrics_files",
    "build_summary",
    "json_bytes",
    "is_scalar",
    "merge_history",
    "redact_secrets",
    "redact_text",
    "render_history_csv",
    "scalars_from_logs",
    "system_rows",
]

_SYSTEM_KEY_RE = re.compile(r"(memory|vram|cpu|gpu|temp|power|util)", re.IGNORECASE)


def is_scalar(value: object) -> bool:
    """True for finite int/float values (bools excluded) or strings."""
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return isinstance(value, str)


def scalars_from_logs(logs: Mapping[str, Any] | None) -> dict[str, int | float]:
    """Keep only finite numeric scalars from one ``on_log`` payload."""
    if not logs:
        return {}
    cleaned: dict[str, int | float] = {}
    for key, value in logs.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(float(value)):
            cleaned[str(key)] = value
    return cleaned


def merge_history(
    buffer_rows: Sequence[Mapping[str, Any]],
    provider_rows: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Merge provider and on_log history, deduplicated by step (buffer wins)."""
    by_step: dict[int, dict[str, Any]] = {}
    extra: list[dict[str, Any]] = []
    for source in (provider_rows, buffer_rows):
        for raw in source:
            step_value = raw.get("step")
            if isinstance(step_value, bool) or not isinstance(step_value, int):
                extra.append({str(k): v for k, v in raw.items() if is_scalar(v)})
                continue
            row = by_step.setdefault(step_value, {"step": step_value})
            epoch = raw.get("epoch")
            if epoch is not None and is_scalar(epoch):
                row["epoch"] = epoch
            for key, value in raw.items():
                if key in ("step", "epoch") or str(key).startswith("_"):
                    continue
                if is_scalar(value):
                    row[str(key)] = value
    merged = [by_step[step] for step in sorted(by_step)]
    merged.extend(extra)
    return merged


def render_history_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render one row per logged step with the union of scalar columns."""
    columns: set[str] = set()
    for row in rows:
        columns.update(key for key, value in row.items() if is_scalar(value))
    ordered = ["step", "epoch"] + sorted(columns - {"step", "epoch"})
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(ordered)
    for row in rows:
        writer.writerow(["" if row.get(col) is None else row.get(col) for col in ordered])
    return out.getvalue()


def build_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    final: Mapping[str, Any] | None = None,
    runtime_seconds: float | None = None,
) -> dict[str, Any]:
    """Build the wandb ``Run.summary`` analogue: last/min/max per numeric key."""
    last: dict[str, Any] = {}
    minimum: dict[str, float] = {}
    maximum: dict[str, float] = {}
    steps: list[int] = []
    for row in rows:
        step = row.get("step")
        if isinstance(step, int) and not isinstance(step, bool):
            steps.append(step)
        for key, value in row.items():
            if key == "step" or not is_scalar(value):
                continue
            last[key] = value
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric = float(value)
                minimum[key] = min(minimum.get(key, numeric), numeric)
                maximum[key] = max(maximum.get(key, numeric), numeric)
    summary: dict[str, Any] = {
        "total_steps": max(steps) if steps else 0,
        "runtime_seconds": runtime_seconds,
        "last": last,
        "min": minimum,
        "max": maximum,
    }
    if final:
        summary["final"] = {str(k): v for k, v in final.items() if is_scalar(v)}
    return summary


def system_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Extract optional resource-sampling rows (GPU/CPU/VRAM/temperature)."""
    extracted: list[dict[str, Any]] = []
    for row in rows:
        resources = {
            key: value
            for key, value in row.items()
            if key not in ("step", "epoch") and is_scalar(value) and _SYSTEM_KEY_RE.search(str(key))
        }
        if not resources:
            continue
        entry: dict[str, Any] = {}
        if row.get("step") is not None:
            entry["step"] = row["step"]
        epoch = row.get("epoch")
        if epoch is not None and is_scalar(epoch):
            entry["epoch"] = epoch
        entry.update(resources)
        extracted.append(entry)
    return extracted


def _json_default(value: Any) -> str:
    return redact_text(str(value))


def json_bytes(payload: Any) -> bytes:
    """Serialize JSON deterministically with a trailing newline."""
    return (json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n").encode(
        "utf-8"
    )


def build_metrics_files(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any] | None = None,
    final: Mapping[str, Any] | None = None,
    runtime_seconds: float | None = None,
    log_text: str | None = None,
) -> dict[str, tuple[str, bytes]]:
    """Return ``{relative_path: (artifact_kind, content_bytes)}`` for an upload."""
    safe_rows = [cast(dict[str, Any], redact_secrets(dict(row))) for row in rows]
    safe_final = cast(dict[str, Any], redact_secrets(dict(final))) if final is not None else None
    safe_config = cast(dict[str, Any], redact_secrets(dict(config or {})))
    files: dict[str, tuple[str, bytes]] = {
        "history.csv": ("metric", render_history_csv(safe_rows).encode("utf-8")),
        "summary.json": (
            "metric",
            json_bytes(build_summary(safe_rows, final=safe_final, runtime_seconds=runtime_seconds)),
        ),
        "config.json": ("config", json_bytes(safe_config)),
    }
    samples = system_rows(safe_rows)
    if samples:
        lines = "".join(json.dumps(row, sort_keys=True) + "\n" for row in samples)
        files["system.jsonl"] = ("log", lines.encode("utf-8"))
    if log_text:
        files["train.log"] = ("log", redact_text(log_text).encode("utf-8"))
    return files


def build_node_metrics_files(
    node_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    runtime_seconds: float | None = None,
) -> dict[str, tuple[str, bytes]]:
    """Return ``nodes/<node-id>/history.csv`` and ``summary.json`` metric files."""
    seen: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for raw_node_id, rows in node_rows.items():
        node_id = validate_node_id(raw_node_id)
        key = node_id.lower()
        prior = seen.get(key)
        if prior is not None:
            raise CheckpointManifestError(f"duplicate node id '{node_id}' collides with '{prior}'")
        seen[key] = node_id
        normalized = merge_history(rows)
        if not normalized:
            continue
        safe_rows = [cast(dict[str, Any], redact_secrets(dict(row))) for row in normalized]
        prefix = f"nodes/{node_id}"
        files[f"{prefix}/history.csv"] = (
            "metric",
            render_history_csv(safe_rows).encode("utf-8"),
        )
        files[f"{prefix}/summary.json"] = (
            "metric",
            json_bytes(build_summary(safe_rows, runtime_seconds=runtime_seconds)),
        )
    return files
