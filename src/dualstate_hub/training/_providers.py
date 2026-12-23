"""Optional metric-provider bridges (wandb and trackio).

These bridges only *read* the provider's finalized history and summary; they
never register a ``report_to`` backend and never patch transformers or trl.
Both libraries are imported lazily, and an injected handle makes both classes
testable without the provider installed.
"""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class MetricsSource(Protocol):
    """A read-only view of the metric history a provider already collected."""

    def history(self) -> list[dict[str, Any]]:
        """Return logged rows (each with a ``step`` key when known)."""
        ...

    def latest(self) -> dict[str, float]:
        """Return the latest/final values per scalar key."""
        ...


def _is_real_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _rows_from(data: Any) -> list[dict[str, Any]]:
    """Normalize a provider history (list of dicts or pandas-like frame) to rows."""
    if data is None:
        return []
    to_dict = getattr(data, "to_dict", None)
    if callable(to_dict):
        try:
            records = to_dict("records")
        except TypeError:
            records = to_dict()
        if isinstance(records, list):
            return [dict(row) for row in records if isinstance(row, dict)]
        if isinstance(records, dict):
            return [dict(records)]
    if isinstance(data, list):
        return [dict(row) for row in data if isinstance(row, dict)]
    if isinstance(data, dict):
        return [dict(data)]
    return [dict(row) for row in data if hasattr(row, "keys")]


class _HandleMetricsSource:
    """Shared duck-typed reader over a wandb/trackio run-like handle."""

    def __init__(self, handle: Any | None = None) -> None:
        self._handle = handle

    def _resolve(self) -> Any | None:
        return self._handle

    def history(self) -> list[dict[str, Any]]:
        handle = self._resolve()
        if handle is None:
            return []
        history = getattr(handle, "history", None)
        if history is None:
            return []
        data = history() if callable(history) else history
        return _rows_from(data)

    def latest(self) -> dict[str, float]:
        handle = self._resolve()
        if handle is None:
            return {}
        summary = getattr(handle, "summary", None)
        if summary is None:
            return {}
        mapping = dict(summary) if not isinstance(summary, dict) else summary
        latest: dict[str, float] = {}
        for key, value in mapping.items():
            if _is_real_number(value):
                latest[str(key)] = float(value)
        return latest


class WandbMetricsSource(_HandleMetricsSource):
    """Read wandb's finalized ``run.history`` and ``run.summary``.

    Pass an explicit ``run`` handle in tests; otherwise ``wandb.run`` is read
    lazily from an already-initialized wandb session (wandb is never imported
    just for detection).
    """

    def __init__(self, run: Any | None = None) -> None:
        super().__init__(run)

    def _resolve(self) -> Any | None:
        if self._handle is not None:
            return self._handle
        try:
            import wandb  # type: ignore[import-not-found]
        except ImportError:
            return None
        return getattr(wandb, "run", None)


class TrackioMetricsSource(_HandleMetricsSource):
    """Read trackio's logged history for the active or given run.

    Pass an explicit run handle in tests; otherwise a lazily imported trackio
    module is asked for its current run (``get_run``/``run``/``current_run``)
    and the handle's duck-typed ``history``/``summary`` attributes are read.
    """

    def __init__(self, run: Any | None = None, *, project: str | None = None) -> None:
        super().__init__(run)
        self._project = project

    def _resolve(self) -> Any | None:
        if self._handle is not None:
            return self._handle
        try:
            import trackio  # type: ignore[import-not-found]
        except ImportError:
            return None
        for attr in ("get_run", "current_run", "run"):
            candidate = getattr(trackio, attr, None)
            if callable(candidate):
                try:
                    resolved = candidate(self._project) if attr == "get_run" else candidate()
                except TypeError:
                    resolved = candidate()
                if resolved is not None:
                    return resolved
            elif candidate is not None:
                return candidate
        return None
