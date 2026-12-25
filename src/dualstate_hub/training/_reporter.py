"""Framework-agnostic checkpoint reporter for manual training loops.

``CheckpointReporter`` records scalar metrics, stages ``history.csv``,
``summary.json``, a redacted ``config.json`` and optional artifacts, and calls
``DualStateApi.push_checkpoint``. It imports no training framework, so plain
PyTorch, scikit-learn, federated runtimes and custom trainers can use it.
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import logging
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, cast

from dualstate_hub._redaction import redact_secrets, redact_text
from dualstate_hub._version import __version__
from dualstate_hub.checkpoint import (
    default_label_prefix,
    format_label,
    infer_kind,
    next_label_with_prefix,
    validate_kind,
    validate_node_id,
)
from dualstate_hub.errors import CheckpointManifestError
from dualstate_hub.training._archive import (
    build_metrics_files,
    build_node_metrics_files,
    is_scalar,
    merge_history,
    scalars_from_logs,
)

logger = logging.getLogger(__name__)

_EXCLUDED_SAVED_NAMES = frozenset(
    {
        "training_args.bin",
        "credentials.json",
        "credential.json",
        "secrets.json",
        ".netrc",
        ".git-credentials",
        ".htpasswd",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
    }
)
_EXCLUDED_SAVED_SUFFIXES = (".pem", ".key", ".p12", ".pfx")


def _is_credential_filename(name: str) -> bool:
    lowered = name.lower()
    if lowered in _EXCLUDED_SAVED_NAMES:
        return True
    if lowered == ".env" or lowered.startswith(".env."):
        return True
    return lowered.endswith(_EXCLUDED_SAVED_SUFFIXES)


def _scrub_log_file(path: Path) -> None:
    try:
        raw = path.read_bytes()
    except OSError:
        return
    if b"\x00" in raw:
        return
    text = raw.decode("utf-8", errors="surrogateescape")
    cleaned = redact_text(text)
    if cleaned != text:
        path.write_bytes(cleaned.encode("utf-8", errors="surrogateescape"))


_VERSION_PACKAGES = (
    "transformers",
    "trl",
    "torch",
    "scikit-learn",
    "joblib",
    "skops",
    "onnx",
    "trackio",
    "wandb",
    "datasets",
)


def _version_pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for package in _VERSION_PACKAGES:
        try:
            pins[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            continue
    return pins


def _copy_into(
    dest_root: Path,
    prefix: str,
    source: Path,
    kinds: dict[str, str],
    *,
    skip_secret_files: bool = False,
) -> list[str]:
    added: list[str] = []
    if source.is_dir():
        for nested in sorted(source.rglob("*")):
            if not nested.is_file():
                continue
            rel = f"{prefix}/{nested.relative_to(source).as_posix()}"
            if skip_secret_files and _is_credential_filename(nested.name):
                logger.warning(
                    "dualstate-hub skipped credential-like file from checkpoint: %s", rel
                )
                continue
            target = dest_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(nested, target)
            kinds[rel] = infer_kind(rel, "checkpoint")
            added.append(rel)
    elif source.is_file():
        rel = f"{prefix}/{source.name}"
        if skip_secret_files and _is_credential_filename(source.name):
            logger.warning("dualstate-hub skipped credential-like file from checkpoint: %s", rel)
            return added
        target = dest_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        kinds[rel] = infer_kind(rel, "checkpoint")
        added.append(rel)
    return added


class CheckpointReporter:
    """Record metrics and push checkpoint archives for any training loop.

    The reporter is transformer-free. Use it as a context manager so pending
    background uploads are joined on exit::

        with CheckpointReporter(run_id=run.id, repo="alice/pt-run", mode="local") as rep:
            for step, batch in enumerate(loader):
                loss = train_step(batch)
                rep.log({"loss": loss}, step=step)
            rep.save(files=out_dir)
    """

    def __init__(
        self,
        api: Any | None = None,
        *,
        run_id: str | None = None,
        repo: str | None = None,
        framework: str | None = None,
        mode: str = "local",
        label_prefix: str | None = None,
        artifacts: dict[str, Any] | None = None,
        metrics_source: Any | None = None,
        namespace: str | None = None,
        metadata: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        primary_metric: str | None = None,
        metric_meta: dict[str, dict[str, Any]] | None = None,
        fail_on_error: bool = False,
        background: bool = False,
    ) -> None:
        self._api = api
        self.run_id = run_id
        self.repo = repo
        self.framework = framework
        self.mode = mode
        self._explicit_label_prefix = label_prefix is not None
        self.label_prefix = label_prefix if label_prefix is not None else default_label_prefix(mode)
        self.artifacts: dict[str, Any] = dict(artifacts or {})
        self.metrics_source = metrics_source
        self.namespace = namespace
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.config: dict[str, Any] = dict(config or {})
        self.primary_metric = primary_metric
        self.metric_meta = dict(metric_meta) if metric_meta else None
        self.fail_on_error = fail_on_error
        self.background = background

        self.errors: list[Exception] = []
        self._rows: list[dict[str, Any]] = []
        self._node_rows: dict[str, list[dict[str, Any]]] = {}
        self._node_last_steps: dict[str, int | None] = {}
        self._node_ids: dict[str, str] = {}
        self._started_at = time.time()
        self._last_step: int | None = None
        self._saves = 0
        self._executor: ThreadPoolExecutor | None = None
        self._futures: list[Future[Any]] = []

    # -- lifecycle ------------------------------------------------------
    def begin(self) -> None:
        """Reset per-fit buffers and the runtime clock."""
        self._rows = []
        self._node_rows = {}
        self._node_last_steps = {}
        self._node_ids = {}
        self._started_at = time.time()
        self._last_step = None

    def log(
        self,
        scalars: Mapping[str, object],
        step: int | None = None,
        epoch: int | float | None = None,
    ) -> None:
        """Record finite numeric scalars keyed by step (auto-incrementing when omitted)."""
        cleaned = scalars_from_logs(dict(scalars))
        if not cleaned:
            return
        if step is None:
            step = 0 if self._last_step is None else self._last_step + 1
        self._last_step = step
        self._record_into(self._rows, step, epoch, cleaned)

    def log_node(
        self,
        node_id: str,
        scalars: Mapping[str, object],
        step: int | None = None,
        epoch: int | float | None = None,
    ) -> None:
        """Record one participant's scalar history independently of the root curve."""
        validated = validate_node_id(node_id)
        key = validated.lower()
        existing = self._node_ids.get(key)
        if existing is not None and existing != validated:
            raise CheckpointManifestError(
                f"duplicate node id '{validated}' collides with '{existing}'"
            )
        if existing is None:
            self._node_ids[key] = validated
        cleaned = scalars_from_logs(dict(scalars))
        if not cleaned:
            return
        rows = self._node_rows.setdefault(validated, [])
        last_step = self._node_last_steps.get(validated)
        if step is None:
            step = 1 if last_step is None else last_step + 1
        self._node_last_steps[validated] = step
        self._record_into(rows, step, epoch, cleaned)

    @staticmethod
    def _record_into(
        rows: list[dict[str, Any]],
        step: int,
        epoch: int | float | None,
        scalars: dict[str, int | float],
    ) -> None:
        for row in rows:
            if row.get("step") == step:
                if epoch is not None:
                    row["epoch"] = epoch
                row.update(scalars)
                return
        new_row: dict[str, Any] = {"step": step, **scalars}
        if epoch is not None:
            new_row["epoch"] = epoch
        rows.append(new_row)

    def _get_api(self) -> Any:
        if self._api is None:
            from dualstate_hub.api import DualStateApi

            self._api = DualStateApi()
        return self._api

    def _ensure_run(self, api: Any) -> str:
        if self.run_id:
            return str(self.run_id)
        payload = cast(dict[str, Any], redact_secrets(dict(self.metadata)))
        title = payload.get("title")
        if isinstance(title, str):
            title = redact_text(title)
        framework = self.framework if self.framework is not None else payload.get("framework")
        created = api.create_training_run(
            title=title,
            mode=self.mode,
            framework=framework,
            base_model=payload.get("base_model"),
            datasets=payload.get("datasets"),
            namespace=payload.get("namespace"),
            organization=payload.get("organization"),
            metadata=payload,
        )
        self.run_id = str(created.id)
        return self.run_id

    # -- archive assembly -----------------------------------------------
    def _provider_rows(self) -> tuple[list[dict[str, Any]], dict[str, float]]:
        source = self.metrics_source
        if source is None:
            return [], {}
        try:
            history = source.history() if hasattr(source, "history") else []
            latest = source.latest() if hasattr(source, "latest") else {}
        except Exception as exc:
            logger.warning("dualstate-hub metrics source failed: %s", exc)
            return [], {}
        rows = [dict(row) for row in history if isinstance(row, dict)]
        values: dict[str, float] = {}
        for key, value in dict(latest).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values[str(key)] = float(value)
        return rows, values

    def _build_config(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        config: dict[str, Any] = {
            "framework": self.framework,
            "mode": self.mode,
            "versions": _version_pins(),
            "tool": f"dualstate-hub/{__version__}",
        }
        config.update(self.config)
        if extra:
            config.update(extra)
        if self.metadata:
            config["run_metadata"] = self.metadata
        datasets = self.metadata.get("datasets")
        if datasets is not None:
            config["datasets"] = datasets
        return cast(dict[str, Any], redact_secrets(config))

    def _resolve_label(self, api: Any) -> str | None:
        if not self._explicit_label_prefix:
            return None
        try:
            repo_id = api._resolve_checkpoint_repo(  # noqa: SLF001
                self.repo, namespace=self.namespace, run_id=self.run_id
            )
            existing = getattr(api, "_existing_checkpoint_labels", None)
            if callable(existing):
                labels = sorted(str(label) for label in existing(repo_id))
            else:
                summary = api._checkpoint_summary(repo_id) or {}  # noqa: SLF001
                labels = [
                    str(entry.get("label"))
                    for entry in summary.get("uploads") or []
                    if isinstance(entry, dict) and entry.get("label")
                ]
            return next_label_with_prefix(labels, self.label_prefix)
        except Exception:
            return format_label(self.label_prefix, self._saves)

    @staticmethod
    def _iter_files(
        files: str | Path | Sequence[str | Path] | None,
    ) -> list[Path]:
        if files is None:
            return []
        if isinstance(files, (str, Path)):
            return [Path(files)]
        return [Path(item) for item in files]

    def save(
        self,
        files: str | Path | Sequence[str | Path] | None = None,
        *,
        label: str | None = None,
        round: int | None = None,
        step: int | None = None,
        metrics: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        log_text: str | None = None,
        primary_metric: str | None = None,
        metric_meta: dict[str, dict[str, Any]] | None = None,
    ) -> Any | None:
        """Stage and upload one archive: metrics files, optional saved files and artifacts."""
        self._saves += 1
        staging: Path | None = None
        try:
            api = self._get_api()
            run_id = self._ensure_run(api)
            provider_rows, provider_latest = self._provider_rows()
            rows = merge_history(self._rows, provider_rows)
            runtime = time.time() - self._started_at if self._started_at else None
            latest_row = rows[-1] if rows else {}
            final: dict[str, Any] = {
                **provider_latest,
                **{key: value for key, value in latest_row.items() if key != "step"},
            }
            archive = build_metrics_files(
                rows,
                config=self._build_config(config),
                final=final,
                runtime_seconds=runtime,
                log_text=log_text,
            )
            archive.update(
                build_node_metrics_files(
                    {
                        node_id: node_rows
                        for node_id, node_rows in self._node_rows.items()
                        if node_rows
                    },
                    runtime_seconds=runtime,
                )
            )
            staging = Path(tempfile.mkdtemp(prefix="dshub_train_upload_"))
            kinds: dict[str, str] = {}
            for rel, (file_kind, content) in archive.items():
                target = staging / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                kinds[rel] = file_kind
            for raw in self._iter_files(files):
                for rel in _copy_into(staging, "saved", raw, kinds, skip_secret_files=True):
                    if kinds.get(rel) == "log":
                        _scrub_log_file(staging / rel)
            for kind_name, raw_paths in self.artifacts.items():
                validate_kind(kind_name)
                paths = raw_paths if isinstance(raw_paths, (list, tuple, set)) else [raw_paths]
                for raw in paths:
                    added = _copy_into(staging, "extra", Path(raw), kinds)
                    for rel in added:
                        kinds[rel] = kind_name
                        if kind_name == "log":
                            _scrub_log_file(staging / rel)
            upload_metrics: dict[str, Any] = {
                key: value
                for key, value in final.items()
                if isinstance(value, (int, float, str)) and not isinstance(value, bool)
            }
            if metrics is not None:
                upload_metrics = {
                    str(key): value for key, value in metrics.items() if is_scalar(value)
                }
            upload_metrics = cast(dict[str, Any], redact_secrets(upload_metrics))
            chosen_label = label if label is not None else self._resolve_label(api)
            task_args: dict[str, Any] = {
                "run_id": run_id,
                "local_dir": staging,
                "repo": self.repo,
                "label": chosen_label,
                "metrics": upload_metrics,
                "primary_metric": (
                    primary_metric if primary_metric is not None else self.primary_metric
                ),
                "metric_meta": metric_meta if metric_meta is not None else self.metric_meta,
                "artifacts": kinds,
                "namespace": self.namespace,
                "round": round,
                "step": step,
            }
            if self.background:
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(max_workers=1)
                self._futures.append(self._executor.submit(self._run_upload, api, task_args))
                return None
            return self._run_upload(api, task_args)
        except Exception as exc:  # noqa: BLE001
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            self._handle_failure(exc)
            return None

    def _run_upload(self, api: Any, task_args: dict[str, Any]) -> Any | None:
        staging = task_args.copy()
        root = staging.pop("local_dir")
        try:
            return api.push_checkpoint(local_dir=root, **staging)
        except Exception as exc:  # noqa: BLE001
            if self.fail_on_error:
                raise
            logger.warning("dualstate-hub checkpoint upload failed (%s): %s", self._saves, exc)
            self.errors.append(exc)
            return None
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def _handle_failure(self, exc: Exception) -> None:
        if self.fail_on_error:
            raise exc
        logger.warning("dualstate-hub checkpoint upload failed: %s", exc)
        self.errors.append(exc)

    def drain_errors(self) -> None:
        """Collect exceptions from completed background uploads into ``errors``."""
        remaining: list[Future[Any]] = []
        for future in self._futures:
            if not future.done():
                remaining.append(future)
                continue
            exc = future.exception()
            if isinstance(exc, Exception):
                self.errors.append(exc)
        self._futures = remaining

    def wait(self, timeout: float | None = None) -> None:
        """Wait for background uploads to finish and release the worker thread."""
        try:
            for future in list(self._futures):
                future.result(timeout=timeout)
        finally:
            self._futures = []
            if self._executor is not None:
                self._executor.shutdown(wait=False)
                self._executor = None

    def finish(self, timeout: float | None = None) -> None:
        """Join pending background uploads; safe to call more than once."""
        self.wait(timeout=timeout)

    def __enter__(self) -> CheckpointReporter:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> Literal[False]:
        self.finish()
        return False
