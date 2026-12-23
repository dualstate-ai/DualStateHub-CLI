"""``transformers.TrainerCallback`` factory for transparent checkpoint uploads.

Only the lightweight mixin lives at import time. The factory imports
``transformers`` on first call and builds a subclass of ``TrainerCallback`` so
``import dualstate_hub`` never pulls in a training stack.
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import logging
import shutil
import sys
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dualstate_hub._version import __version__
from dualstate_hub.checkpoint import infer_kind, next_label_with_prefix, validate_kind
from dualstate_hub.errors import DualStateHubError
from dualstate_hub.training._archive import (
    build_metrics_files,
    merge_history,
    redact_secrets,
    scalars_from_logs,
)
from dualstate_hub.training._providers import (
    MetricsSource,
    TrackioMetricsSource,
    WandbMetricsSource,
)

logger = logging.getLogger(__name__)

_INSTALL_HINT = (
    "DualStateCheckpointCallback needs transformers; install it with "
    "'pip install \"dualstate-hub[trainers]\"' (or pip install transformers)."
)
_VERSION_PACKAGES = ("transformers", "trl", "torch", "trackio", "wandb", "datasets")


def detect_metrics_source(report_to: Any) -> MetricsSource | None:
    """Pick a bridge when ``report_to`` names wandb/trackio already imported."""
    if isinstance(report_to, str):
        backends = [report_to]
    elif isinstance(report_to, (list, tuple, set)):
        backends = [str(item) for item in report_to]
    else:
        backends = []
    lowered = {backend.lower() for backend in backends}
    if "wandb" in lowered and "wandb" in sys.modules:
        return WandbMetricsSource()
    if "trackio" in lowered and "trackio" in sys.modules:
        return TrackioMetricsSource()
    return None


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)


def _args_dict(args: Any) -> dict[str, Any]:
    if args is None:
        return {}
    to_dict = getattr(args, "to_dict", None)
    if callable(to_dict):
        try:
            data = to_dict()
        except Exception:
            data = None
        if isinstance(data, dict):
            return {str(key): _jsonable(value) for key, value in data.items()}
    raw = getattr(args, "__dict__", {})
    return {
        str(key): _jsonable(value) for key, value in raw.items() if not str(key).startswith("_")
    }


def _version_pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for package in _VERSION_PACKAGES:
        try:
            pins[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            continue
    return pins


def _copy_into(dest_root: Path, prefix: str, source: Path, kinds: dict[str, str]) -> None:
    if source.is_dir():
        for nested in sorted(source.rglob("*")):
            if not nested.is_file():
                continue
            rel = f"{prefix}/{nested.relative_to(source).as_posix()}"
            target = dest_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(nested, target)
            kinds[rel] = infer_kind(rel, "checkpoint")
    elif source.is_file():
        rel = f"{prefix}/{source.name}"
        target = dest_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        kinds[rel] = infer_kind(rel, "checkpoint")


class _CheckpointCallbackMixin:
    """All callback logic; mixed with ``transformers.TrainerCallback`` by the factory."""

    def __init__(
        self,
        api: Any | None = None,
        *,
        run_id: str | None = None,
        repo: str | None = None,
        label_prefix: str = "round",
        every_n_rounds: int | None = None,
        every_n_steps: int | None = None,
        upload_on_save: bool = True,
        artifacts: dict[str, str | Path | list[Any]] | None = None,
        metrics_source: Any | None = None,
        namespace: str | None = None,
        metadata: dict[str, Any] | None = None,
        fail_on_error: bool = False,
        background: bool = False,
    ) -> None:
        super().__init__()
        self._api = api
        self.run_id = run_id
        self.repo = repo
        self.label_prefix = label_prefix
        self.every_n_rounds = every_n_rounds
        self.every_n_steps = every_n_steps
        self.upload_on_save = upload_on_save
        self._artifacts = dict(artifacts or {})
        self._metrics_source = metrics_source
        self.namespace = namespace
        self._metadata = dict(metadata or {})
        self.fail_on_error = fail_on_error
        self.background = background

        self.errors: list[Exception] = []
        self._rows: list[dict[str, Any]] = []
        self._started_at: float | None = None
        self._save_dir: Path | None = None
        self._model_config: dict[str, Any] = {}
        self._args_dict: dict[str, Any] = {}
        self._train_begins = 0
        self._last_flush_step: int | None = None
        self._last_flush_epoch: int = 0
        self._executor: ThreadPoolExecutor | None = None
        self._futures: list[Future[None]] = []

    # -- helpers --------------------------------------------------------
    def _get_api(self) -> Any:
        if self._api is None:
            from dualstate_hub.api import DualStateApi

            self._api = DualStateApi()
        return self._api

    def _ensure_run(self, api: Any) -> str:
        if self.run_id:
            return str(self.run_id)
        payload = dict(self._metadata)
        created = api.create_training_run(
            title=payload.get("title"),
            mode=payload.get("mode", "local"),
            framework=payload.get("framework"),
            base_model=payload.get("base_model"),
            datasets=payload.get("datasets"),
            namespace=payload.get("namespace"),
            organization=payload.get("organization"),
            metadata=payload,
        )
        self.run_id = str(created.id)
        return self.run_id

    def _resolve_label(self, api: Any) -> str | None:
        if self.label_prefix == "round":
            return None
        try:
            repo_id = api._resolve_checkpoint_repo(  # noqa: SLF001
                self.repo, namespace=self.namespace, run_id=self.run_id
            )
            summary = api._checkpoint_summary(repo_id) or {}  # noqa: SLF001
            labels = [
                str(entry.get("label"))
                for entry in summary.get("uploads") or []
                if isinstance(entry, dict) and entry.get("label")
            ]
            return next_label_with_prefix(labels, self.label_prefix)
        except Exception:
            return f"{self.label_prefix}-{self._train_begins:04d}"

    def _provider_rows(self) -> tuple[list[dict[str, Any]], dict[str, float]]:
        source = self._metrics_source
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

    def _build_config(self) -> dict[str, Any]:
        config: dict[str, Any] = {
            "training_args": self._args_dict,
            "model_config": self._model_config,
            "versions": _version_pins(),
            "tool": f"dualstate-hub/{__version__}",
        }
        if self._metadata:
            config["run_metadata"] = self._metadata
        datasets = self._metadata.get("datasets")
        if datasets is not None:
            config["datasets"] = datasets
        return {key: redact_secrets(value) for key, value in config.items()}

    def _flush(self, reason: str) -> None:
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
            files = build_metrics_files(
                rows,
                config=self._build_config(),
                final=final,
                runtime_seconds=runtime,
            )
            staging = Path(tempfile.mkdtemp(prefix="dshub_train_upload_"))
            kinds: dict[str, str] = {}
            for rel, (kind, content) in files.items():
                target = staging / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                kinds[rel] = kind
            if self._save_dir is not None:
                _copy_into(staging, "saved", self._save_dir, kinds)
            for kind_name, raw_paths in self._artifacts.items():
                validate_kind(kind_name)
                paths = raw_paths if isinstance(raw_paths, (list, tuple, set)) else [raw_paths]
                for raw in paths:
                    before = set(kinds)
                    _copy_into(staging, "extra", Path(raw), kinds)
                    for rel in set(kinds) - before:
                        kinds[rel] = kind_name
            label = self._resolve_label(api)
            metrics = {
                key: value
                for key, value in final.items()
                if isinstance(value, (int, float, str)) and not isinstance(value, bool)
            }
            task_args = {
                "run_id": run_id,
                "local_dir": staging,
                "repo": self.repo,
                "label": label,
                "metrics": metrics,
                "artifacts": kinds,
                "namespace": self.namespace,
            }
            if self.background:
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(max_workers=1)
                self._futures.append(self._executor.submit(self._run_upload, api, task_args))
                return
            self._run_upload(api, task_args)
        except Exception as exc:  # noqa: BLE001
            self._handle_failure(exc)

    def _run_upload(self, api: Any, task_args: dict[str, Any]) -> None:
        staging = task_args.copy()
        root = staging.pop("local_dir")
        try:
            api.push_checkpoint(local_dir=root, **staging)
        except Exception as exc:  # noqa: BLE001
            if self.fail_on_error:
                raise
            logger.warning(
                "dualstate-hub checkpoint upload failed (%s): %s", self._train_begins, exc
            )
            self.errors.append(exc)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def _handle_failure(self, exc: Exception) -> None:
        if self.fail_on_error:
            raise exc
        logger.warning("dualstate-hub checkpoint upload failed: %s", exc)
        self.errors.append(exc)

    def _record(self, step: int, epoch: Any, scalars: dict[str, int | float]) -> None:
        for row in self._rows:
            if row.get("step") == step:
                if epoch is not None:
                    row["epoch"] = epoch
                row.update(scalars)
                return
        new_row: dict[str, Any] = {"step": step, **scalars}
        if epoch is not None:
            new_row["epoch"] = epoch
        self._rows.append(new_row)

    def wait(self, timeout: float | None = None) -> None:
        """Wait for background uploads to finish (no-op when synchronous)."""
        for future in list(self._futures):
            future.result(timeout=timeout)
        self.drain_errors()

    def drain_errors(self) -> None:
        """Collect exceptions from completed background uploads into ``errors``."""
        remaining: list[Future[None]] = []
        for future in self._futures:
            if not future.done():
                remaining.append(future)
                continue
            exc = future.exception()
            if isinstance(exc, Exception):
                self.errors.append(exc)
        self._futures = remaining

    # -- trainer hooks --------------------------------------------------
    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._train_begins += 1
        self._rows = []
        self._started_at = time.time()
        self._save_dir = None
        self._last_flush_step = None
        self._last_flush_epoch = 0
        self._args_dict = _args_dict(args)
        model = kwargs.get("model")
        model_config = getattr(getattr(model, "config", None), "to_dict", None)
        if callable(model_config):
            try:
                raw = model_config()
                self._model_config = raw if isinstance(raw, dict) else {}
            except Exception:
                self._model_config = {}
        else:
            self._model_config = {}
        if self._metrics_source is None:
            self._metrics_source = detect_metrics_source(getattr(args, "report_to", None))
        return control

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> Any:
        scalars = scalars_from_logs(logs if isinstance(logs, dict) else None)
        step = int(getattr(state, "global_step", 0) or 0)
        epoch = getattr(state, "epoch", None)
        if scalars:
            self._record(step, epoch, scalars)
        if (
            self.every_n_steps
            and step > 0
            and step % self.every_n_steps == 0
            and step != self._last_flush_step
        ):
            self._last_flush_step = step
            self._flush("steps")
        return control

    def _epoch_boundary(self, state: Any) -> None:
        epoch_value = getattr(state, "epoch", None)
        if self.every_n_rounds is None or epoch_value is None:
            return
        completed = int(epoch_value)
        if (
            completed > 0
            and completed % self.every_n_rounds == 0
            and completed > self._last_flush_epoch
        ):
            self._last_flush_epoch = completed
            self._flush("rounds")

    def on_evaluate(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._epoch_boundary(state)
        return control

    def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._epoch_boundary(state)
        return control

    def on_save(
        self,
        args: Any,
        state: Any,
        control: Any,
        model: Any = None,
        processing_class: Any = None,
        **kwargs: Any,
    ) -> Any:
        output_dir = getattr(args, "output_dir", None)
        if output_dir:
            step = getattr(state, "global_step", None)
            candidate = Path(str(output_dir)) / f"checkpoint-{step}"
            self._save_dir = candidate if candidate.is_dir() else Path(str(output_dir))
        if self.upload_on_save and self._save_dir is not None:
            self._flush("save")
        return control

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._flush("train_end")
        return control


def DualStateCheckpointCallback(
    api: Any | None = None,
    *,
    run_id: str | None = None,
    repo: str | None = None,
    label_prefix: str = "round",
    every_n_rounds: int | None = None,
    every_n_steps: int | None = None,
    upload_on_save: bool = True,
    artifacts: dict[str, str | Path | list[Any]] | None = None,
    metrics_source: Any | None = None,
    namespace: str | None = None,
    metadata: dict[str, Any] | None = None,
    fail_on_error: bool = False,
    background: bool = False,
) -> Any:
    """Return a ``transformers.TrainerCallback`` that uploads rounds to the hub.

    Importing this function is cheap; ``transformers`` is imported here on call
    and a failure carries the exact install hint.
    """
    try:
        from transformers import TrainerCallback
    except ImportError as exc:
        raise DualStateHubError(_INSTALL_HINT) from exc
    callback_cls = type(
        "DualStateCheckpointCallbackImpl",
        (_CheckpointCallbackMixin, TrainerCallback),
        {},
    )
    return callback_cls(
        api,
        run_id=run_id,
        repo=repo,
        label_prefix=label_prefix,
        every_n_rounds=every_n_rounds,
        every_n_steps=every_n_steps,
        upload_on_save=upload_on_save,
        artifacts=artifacts,
        metrics_source=metrics_source,
        namespace=namespace,
        metadata=metadata,
        fail_on_error=fail_on_error,
        background=background,
    )
