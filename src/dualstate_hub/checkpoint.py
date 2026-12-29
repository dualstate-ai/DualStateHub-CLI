"""Checkpoint manifest and label helpers shared by the SDK, CLI and trainer hooks.

The registry validates every checkpoint commit against the same grammar; this
module builds manifests that satisfy it client-side first, so a malformed label,
kind or reference fails before any bytes are uploaded.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import shutil
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

from dualstate_hub._redaction import redact_secrets
from dualstate_hub.errors import CheckpointManifestError
from dualstate_hub.models import (
    CheckpointFile,
    RepoRef,
    RunManifest,
    TrainingRun,
    UploadManifest,
)

KINDS = frozenset({"checkpoint", "config", "metric", "log", "diagram"})
LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
NODE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
RESERVED_LABELS = frozenset({"main"})
METRICS_MAX_BYTES = 32 * 1024
METRIC_META_MAX_BYTES = 16 * 1024
METRIC_META_MAX_ENTRIES = 64
PRIMARY_METRIC_MAX = 128
METRIC_ROLES = frozenset(
    {
        "loss",
        "accuracy",
        "f1",
        "precision",
        "recall",
        "r2",
        "perplexity",
        "rate",
        "count",
        "time",
        "other",
    }
)
METRIC_SPLITS = frozenset({"train", "val", "test"})
METRIC_DIRECTIONS = frozenset({"lower", "higher", "neutral"})
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")

DEFAULT_KIND_BY_SUFFIX = {
    ".safetensors": "checkpoint",
    ".pt": "checkpoint",
    ".pth": "checkpoint",
    ".ckpt": "checkpoint",
    ".bin": "checkpoint",
    ".gguf": "checkpoint",
    ".adapter": "checkpoint",
    ".joblib": "checkpoint",
    ".pkl": "checkpoint",
    ".pickle": "checkpoint",
    ".skops": "checkpoint",
    ".npz": "checkpoint",
    ".onnx": "checkpoint",
    ".json": "config",
    ".yaml": "config",
    ".yml": "config",
    ".toml": "config",
    ".log": "log",
    ".txt": "log",
    ".jsonl": "log",
    ".md": "log",
    ".markdown": "log",
    ".csv": "metric",
    ".png": "diagram",
    ".jpg": "diagram",
    ".jpeg": "diagram",
    ".pdf": "diagram",
}

_ROUND_RE = re.compile(r"^round-(\d+)$")
_STEP_RE = re.compile(r"^step-(\d+)$")
_PREFIX_WIDTHS = {"upload": 6}


def now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 form."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_label(label: str) -> str:
    """Validate a client-supplied upload label and return it."""
    if label in RESERVED_LABELS or not LABEL_RE.fullmatch(label):
        raise CheckpointManifestError(f"invalid upload label '{label}'")
    return label


def validate_node_id(node_id: str) -> str:
    """Validate a per-participant node id and return it."""
    if not isinstance(node_id, str) or not NODE_ID_RE.fullmatch(node_id) or ".." in node_id:
        raise CheckpointManifestError(f"invalid node id '{node_id}'")
    return node_id


def validate_kind(kind: str) -> str:
    """Validate an artifact kind against the five allowed kinds."""
    if kind not in KINDS:
        raise CheckpointManifestError(f"unknown artifact kind '{kind}'")
    return kind


def infer_kind(path: str, default: str = "checkpoint") -> str:
    """Infer an artifact kind from a file suffix, falling back to ``default``."""
    suffix = "." + path.rsplit(".", 1)[-1].lower() if "." in path else ""
    return DEFAULT_KIND_BY_SUFFIX.get(suffix, default)


def sha256_hex(path: Path) -> tuple[str, int]:
    """Return the bare 64-hex sha256 and byte size of a file."""
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            hasher.update(chunk)
            total += len(chunk)
    return hasher.hexdigest(), total


def default_label_prefix(mode: str) -> str:
    """Return the default upload label prefix for a run mode."""
    return "round" if mode in ("federated", "simulation") else "upload"


def format_label(prefix: str, number: int) -> str:
    """Format an ``<prefix>-NNNN`` upload label for a numeric sequence."""
    width = _PREFIX_WIDTHS.get(prefix, 4)
    return f"{prefix}-{number:0{width}d}"


def next_label_with_prefix(existing_labels: Iterable[str], prefix: str = "round") -> str:
    """Return the next ``<prefix>-NNNN`` label after the existing labels."""
    pattern = re.compile(rf"^{re.escape(prefix)}-(\d+)$")
    highest = 0
    for label in existing_labels:
        match = pattern.fullmatch(label)
        if match:
            highest = max(highest, int(match.group(1)))
    return format_label(prefix, highest + 1)


def next_round_label(existing_labels: Iterable[str]) -> str:
    """Return the next ``round-NNNN`` label after the existing labels."""
    return next_label_with_prefix(existing_labels, "round")


def _clean_metrics(metrics: dict[str, object] | None) -> dict[str, object]:
    if not metrics:
        return {}
    cleaned: dict[str, object] = {}
    for key, value in metrics.items():
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        if isinstance(value, (int, float, str)):
            cleaned[str(key)] = value
    sanitized = cast(dict[str, object], redact_secrets(cleaned))
    encoded = json.dumps(sanitized, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(encoded) > METRICS_MAX_BYTES:
        raise CheckpointManifestError("manifest metrics exceeds 32 KiB")
    return sanitized


def clean_primary_metric(value: str | None) -> str | None:
    """Validate the optional ``primary_metric`` field; blank values are omitted."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise CheckpointManifestError("manifest primary_metric must be a string or null")
    trimmed = value.strip()
    if not trimmed:
        return None
    if len(trimmed) > PRIMARY_METRIC_MAX:
        raise CheckpointManifestError("manifest primary_metric exceeds 128 characters")
    if _CONTROL_CHARS.search(trimmed):
        raise CheckpointManifestError("manifest primary_metric must not contain control characters")
    return trimmed


def clean_metric_meta(
    meta: dict[str, dict[str, object]] | None,
) -> dict[str, dict[str, object]] | None:
    """Validate ``metric_meta`` without secret redaction; empty values are omitted."""
    if meta is None:
        return None
    if not isinstance(meta, dict):
        raise CheckpointManifestError("manifest metric_meta must be an object or null")
    if not meta:
        return None
    if len(meta) > METRIC_META_MAX_ENTRIES:
        raise CheckpointManifestError("manifest metric_meta has more than 64 entries")
    allowed = {"label", "role", "split", "direction"}
    cleaned: dict[str, dict[str, object]] = {}
    for key, entry in meta.items():
        if not isinstance(key, str) or not key.strip() or len(key) > 128:
            raise CheckpointManifestError(
                "manifest metric_meta keys must be non-empty strings up to 128"
            )
        if not isinstance(entry, dict):
            raise CheckpointManifestError(f"manifest metric_meta['{key}'] must be an object")
        unknown = [field for field in entry if field not in allowed]
        if unknown:
            raise CheckpointManifestError(
                f"manifest metric_meta['{key}'] has unknown field '{unknown[0]}'"
            )
        label = entry.get("label")
        if label is not None:
            if not isinstance(label, str) or not label.strip():
                raise CheckpointManifestError(
                    f"manifest metric_meta['{key}'].label must be a non-empty string"
                )
            if len(label) > 64:
                raise CheckpointManifestError(
                    f"manifest metric_meta['{key}'].label exceeds 64 characters"
                )
        for field, choices in (
            ("role", METRIC_ROLES),
            ("split", METRIC_SPLITS),
            ("direction", METRIC_DIRECTIONS),
        ):
            value = entry.get(field)
            if value is not None and (not isinstance(value, str) or value not in choices):
                raise CheckpointManifestError(f"manifest metric_meta['{key}'].{field} is invalid")
        cleaned[key] = dict(entry)
    try:
        encoded = json.dumps(cleaned, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CheckpointManifestError("manifest metric_meta must be JSON-serializable") from exc
    if len(encoded) > METRIC_META_MAX_BYTES:
        raise CheckpointManifestError("manifest metric_meta exceeds 16 KiB")
    return cleaned


def _ref_dict(ref: RepoRef | dict[str, object] | None) -> dict[str, object] | None:
    if ref is None:
        return None
    if isinstance(ref, RepoRef):
        data = ref.model_dump()
    else:
        data = dict(ref)
    namespace = data.get("namespace")
    name = data.get("name")
    if not isinstance(namespace, str) or not isinstance(name, str):
        raise CheckpointManifestError("repository reference needs namespace and name")
    revision = data.get("revision")
    return {
        "namespace": namespace,
        "name": name,
        "revision": revision if isinstance(revision, str) and revision else "main",
    }


def build_run_manifest(
    run: TrainingRun,
    repo_id: str,
    *,
    tool: str | None = None,
    updated_at: str | None = None,
) -> RunManifest:
    """Build the root ``run.json`` from a training run and the checkpoint repo id."""
    if "/" not in repo_id:
        raise CheckpointManifestError("checkpoint repository id needs namespace/name")
    namespace, name = repo_id.split("/", 1)
    base_model = run.baseModel.model_dump() if run.baseModel is not None else None
    datasets = [entry.model_dump() for entry in run.datasets]
    return RunManifest(
        schema_version=1,
        run_id=run.id,
        namespace=namespace,
        name=name,
        base_model=RepoRef.model_validate(_ref_dict(base_model)) if base_model else None,
        datasets=[
            RepoRef.model_validate(ref)
            for ref in (_ref_dict(entry) for entry in datasets)
            if ref is not None
        ],
        created_at=run.createdAt or now_iso(),
        updated_at=updated_at or now_iso(),
        tool=tool,
    )


def build_upload_manifest(
    label: str,
    files: list[CheckpointFile],
    *,
    kind: str = "checkpoint",
    metrics: dict[str, object] | None = None,
    primary_metric: str | None = None,
    metric_meta: dict[str, dict[str, object]] | None = None,
    round_number: int | None = None,
    step: int | None = None,
    tool: str | None = None,
    created_at: str | None = None,
) -> UploadManifest:
    """Build and validate the ``<label>/manifest.json`` for one upload."""
    validate_label(label)
    validate_kind(kind)
    if round_number is None:
        match = _ROUND_RE.fullmatch(label)
        if match:
            round_number = int(match.group(1))
    if step is None:
        match = _STEP_RE.fullmatch(label)
        if match:
            step = int(match.group(1))
    for entry in files:
        validate_kind(entry.kind)
        if not entry.path.startswith(f"{label}/"):
            raise CheckpointManifestError(
                f"manifest file path '{entry.path}' is outside '{label}/'"
            )
        if entry.path == f"{label}/manifest.json":
            raise CheckpointManifestError(f"{label}/manifest.json must not be listed in files")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", entry.sha256):
            raise CheckpointManifestError(f"manifest file '{entry.path}' needs a 64-hex sha256")
    return UploadManifest(
        schema_version=1,
        label=label,
        round=round_number,
        step=step,
        kind=kind,
        created_at=created_at or now_iso(),
        tool=tool,
        metrics=_clean_metrics(metrics),
        primary_metric=clean_primary_metric(primary_metric),
        metric_meta=clean_metric_meta(metric_meta),
        files=sorted(files, key=lambda item: item.path),
    )


def manifest_to_json(model: RunManifest | UploadManifest) -> bytes:
    """Serialize a manifest deterministically with a trailing newline."""
    payload = model.model_dump(exclude_none=True)
    if not payload.get("primary_metric"):
        payload.pop("primary_metric", None)
    if not payload.get("metric_meta"):
        payload.pop("metric_meta", None)
    return (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")


def parse_repo_ref(spec: str) -> RepoRef:
    """Parse ``namespace/name[@revision]`` into a :class:`RepoRef`."""
    raw = spec.strip()
    revision: str | None = None
    if "@" in raw:
        raw, revision = raw.rsplit("@", 1)
    if "/" not in raw:
        raise CheckpointManifestError(f"repository reference '{spec}' needs namespace/name")
    namespace, name = raw.split("/", 1)
    if not namespace or not name:
        raise CheckpointManifestError(f"repository reference '{spec}' needs namespace/name")
    return RepoRef(namespace=namespace, name=name, revision=revision)


def _clean_relative_path(rel: str) -> str:
    cleaned = rel.strip().replace("\\", "/").lstrip("/")
    parts = [part for part in cleaned.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise CheckpointManifestError(f"unsafe upload path '{rel}'")
    path = "/".join(parts)
    if path == "manifest.json":
        raise CheckpointManifestError("'manifest.json' is reserved for the upload manifest")
    return path


def collect_checkpoint_files(
    local_dir: str | Path,
    *,
    artifacts: dict[str, str] | None = None,
    files: dict[str, str] | list[str | Path] | None = None,
    default_kind: str = "checkpoint",
) -> list[tuple[Path, str, str]]:
    """Resolve upload candidates as ``(source_path, relative_path, kind)`` triples."""
    validate_kind(default_kind)
    root = Path(local_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder does not exist: {root}")

    mapping: dict[str, str] | None = None
    if artifacts is not None:
        mapping = artifacts
    elif isinstance(files, dict):
        mapping = files

    found: dict[str, tuple[Path, str]] = {}
    if mapping is not None:
        for raw_rel, raw_kind in sorted(mapping.items()):
            rel = _clean_relative_path(raw_rel)
            kind = validate_kind(raw_kind)
            source = root / rel
            if not source.is_file():
                raise CheckpointManifestError(f"file '{raw_rel}' does not exist in {root}")
            found[rel] = (source, kind)
    elif files is not None:
        for item in files:
            candidate = Path(item)
            source = candidate if candidate.is_absolute() else root / candidate
            if not source.exists():
                raise CheckpointManifestError(f"path '{item}' does not exist in {root}")
            if source.is_dir():
                for nested in sorted(source.rglob("*")):
                    if not nested.is_file() or ".git" in nested.parts:
                        continue
                    try:
                        rel = nested.relative_to(root).as_posix()
                    except ValueError:
                        rel = nested.relative_to(source.parent).as_posix()
                    rel = _clean_relative_path(rel)
                    found[rel] = (nested, infer_kind(rel, default_kind))
            else:
                try:
                    rel = source.relative_to(root).as_posix()
                except ValueError:
                    rel = source.name
                rel = _clean_relative_path(rel)
                found[rel] = (source, infer_kind(rel, default_kind))
    else:
        for nested in sorted(root.rglob("*")):
            if not nested.is_file() or ".git" in nested.parts:
                continue
            rel = nested.relative_to(root).as_posix()
            rel = _clean_relative_path(rel)
            found[rel] = (nested, infer_kind(rel, default_kind))

    return [(src, rel, kind) for rel, (src, kind) in sorted(found.items())]


@dataclasses.dataclass
class StagedCheckpoint:
    """A staged upload tree ready to pass to ``upload_folder``."""

    root: Path
    manifest: UploadManifest


def stage_checkpoint_upload(
    run: TrainingRun,
    repo_id: str,
    label: str,
    entries: list[tuple[Path, str, str]],
    *,
    kind: str = "checkpoint",
    metrics: dict[str, object] | None = None,
    primary_metric: str | None = None,
    metric_meta: dict[str, dict[str, object]] | None = None,
    round_number: int | None = None,
    step: int | None = None,
    tool: str | None = None,
) -> StagedCheckpoint:
    """Build ``run.json``, copy files under ``<label>/`` and write the manifest."""
    validate_label(label)
    validate_kind(kind)
    if not entries:
        raise CheckpointManifestError("no files to upload")
    root = Path(tempfile.mkdtemp(prefix="dshub_checkpoint_"))
    label_dir = root / label
    label_dir.mkdir(parents=True)
    manifest_files: list[CheckpointFile] = []
    for source, rel, entry_kind in entries:
        dest = label_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        digest, size = sha256_hex(dest)
        manifest_files.append(
            CheckpointFile(path=f"{label}/{rel}", kind=entry_kind, bytes=size, sha256=digest)
        )
    manifest = build_upload_manifest(
        label,
        manifest_files,
        kind=kind,
        metrics=metrics,
        primary_metric=primary_metric,
        metric_meta=metric_meta,
        round_number=round_number,
        step=step,
        tool=tool,
    )
    (label_dir / "manifest.json").write_bytes(manifest_to_json(manifest))
    run_manifest = build_run_manifest(run, repo_id, tool=tool, updated_at=now_iso())
    (root / "run.json").write_bytes(manifest_to_json(run_manifest))
    return StagedCheckpoint(root=root, manifest=manifest)
