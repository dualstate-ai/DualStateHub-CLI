"""``transformers.TrainerCallback`` factory for transparent checkpoint uploads.

Only the lightweight mixin lives at import time. The factory imports
``transformers`` on first call and builds a subclass of ``TrainerCallback`` so
``import dualstate_hub`` never pulls in a training stack.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from dualstate_hub.errors import DualStateHubError
from dualstate_hub.training._archive import scalars_from_logs
from dualstate_hub.training._providers import (
    MetricsSource,
    TrackioMetricsSource,
    WandbMetricsSource,
)
from dualstate_hub.training._reporter import CheckpointReporter

logger = logging.getLogger(__name__)

_INSTALL_HINT = (
    "DualStateCheckpointCallback needs transformers; install it with "
    "'pip install \"dualstate-hub[trainers]\"' (or pip install transformers)."
)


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


class _CheckpointCallbackMixin:
    """All callback logic; mixed with ``transformers.TrainerCallback`` by the factory."""

    def __init__(
        self,
        api: Any | None = None,
        *,
        run_id: str | None = None,
        repo: str | None = None,
        framework: str | None = None,
        mode: str | None = None,
        label_prefix: str | None = None,
        every_n_rounds: int | None = None,
        every_n_steps: int | None = None,
        upload_on_save: bool = True,
        artifacts: dict[str, str | Path | list[Any]] | None = None,
        metrics_source: Any | None = None,
        namespace: str | None = None,
        metadata: dict[str, Any] | None = None,
        primary_metric: str | None = None,
        metric_meta: dict[str, dict[str, Any]] | None = None,
        fail_on_error: bool = False,
        background: bool = False,
    ) -> None:
        super().__init__()
        meta = dict(metadata or {})
        resolved_framework = framework if framework is not None else meta.get("framework")
        if run_id is None and resolved_framework is None:
            resolved_framework = "trl"
        resolved_mode = str(mode if mode is not None else meta.get("mode") or "local")
        self._reporter = CheckpointReporter(
            api,
            run_id=run_id,
            repo=repo,
            framework=resolved_framework,
            mode=resolved_mode,
            label_prefix=label_prefix,
            artifacts=artifacts,
            metrics_source=metrics_source,
            namespace=namespace,
            metadata=meta,
            primary_metric=primary_metric,
            metric_meta=metric_meta,
            fail_on_error=fail_on_error,
            background=background,
        )
        self.every_n_rounds = every_n_rounds
        self.every_n_steps = every_n_steps
        self.upload_on_save = upload_on_save
        self._save_dir: Path | None = None
        self._last_flush_step: int | None = None
        self._last_flush_epoch: int = 0

    @property
    def run_id(self) -> str | None:
        return self._reporter.run_id

    @property
    def repo(self) -> str | None:
        return self._reporter.repo

    @property
    def framework(self) -> str | None:
        return self._reporter.framework

    @property
    def mode(self) -> str:
        return self._reporter.mode

    @property
    def label_prefix(self) -> str:
        return self._reporter.label_prefix

    @property
    def namespace(self) -> str | None:
        return self._reporter.namespace

    @property
    def fail_on_error(self) -> bool:
        return self._reporter.fail_on_error

    @property
    def background(self) -> bool:
        return self._reporter.background

    @property
    def errors(self) -> list[Exception]:
        return self._reporter.errors

    def wait(self, timeout: float | None = None) -> None:
        """Wait for background uploads to finish (no-op when synchronous)."""
        self._reporter.wait(timeout=timeout)

    def drain_errors(self) -> None:
        """Collect exceptions from completed background uploads into ``errors``."""
        self._reporter.drain_errors()

    def _flush(self, reason: str) -> None:
        self._reporter.save(files=self._save_dir)

    # -- trainer hooks --------------------------------------------------
    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._reporter.begin()
        self._save_dir = None
        self._last_flush_step = None
        self._last_flush_epoch = 0
        args_dict = _args_dict(args)
        model = kwargs.get("model")
        model_config = getattr(getattr(model, "config", None), "to_dict", None)
        captured: dict[str, Any] = {}
        if callable(model_config):
            try:
                raw = model_config()
                captured = raw if isinstance(raw, dict) else {}
            except Exception:
                captured = {}
        captured = {str(key): _jsonable(value) for key, value in captured.items()}
        self._reporter.config = {
            "training_args": args_dict,
            "model_config": captured,
        }
        if self._reporter.metrics_source is None:
            self._reporter.metrics_source = detect_metrics_source(getattr(args, "report_to", None))
        return control

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> Any:
        scalars = scalars_from_logs(logs if isinstance(logs, dict) else None)
        step = int(getattr(state, "global_step", 0) or 0)
        epoch = getattr(state, "epoch", None)
        if scalars:
            self._reporter.log(scalars, step=step, epoch=epoch)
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
    framework: str | None = None,
    mode: str | None = None,
    label_prefix: str | None = None,
    every_n_rounds: int | None = None,
    every_n_steps: int | None = None,
    upload_on_save: bool = True,
    artifacts: dict[str, str | Path | list[Any]] | None = None,
    metrics_source: Any | None = None,
    namespace: str | None = None,
    metadata: dict[str, Any] | None = None,
    primary_metric: str | None = None,
    metric_meta: dict[str, dict[str, Any]] | None = None,
    fail_on_error: bool = False,
    background: bool = False,
) -> Any:
    """Return a ``transformers.TrainerCallback`` that uploads rounds to the hub.

    Importing this function is cheap; ``transformers`` is imported here on call
    and a failure carries the exact install hint. When the callback creates a
    run automatically, the framework defaults to ``trl`` unless passed in
    ``framework`` or ``metadata["framework"]``.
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
        framework=framework,
        mode=mode,
        label_prefix=label_prefix,
        every_n_rounds=every_n_rounds,
        every_n_steps=every_n_steps,
        upload_on_save=upload_on_save,
        artifacts=artifacts,
        metrics_source=metrics_source,
        namespace=namespace,
        metadata=metadata,
        primary_metric=primary_metric,
        metric_meta=metric_meta,
        fail_on_error=fail_on_error,
        background=background,
    )
