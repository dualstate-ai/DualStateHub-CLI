"""Transparent training hooks: upload checkpoints and metric archives to the hub.

Nothing in this package imports ``transformers``, ``trl``, ``wandb`` or
``trackio`` at import time; providers and the ``TrainerCallback`` subclass are
loaded lazily on first use, so ``import dualstate_hub`` stays lightweight.
"""

from dualstate_hub.training._callback import (
    DualStateCheckpointCallback,
    detect_metrics_source,
)
from dualstate_hub.training._providers import (
    MetricsSource,
    TrackioMetricsSource,
    WandbMetricsSource,
)
from dualstate_hub.training._reporter import CheckpointReporter

__all__ = [
    "CheckpointReporter",
    "DualStateCheckpointCallback",
    "MetricsSource",
    "TrackioMetricsSource",
    "WandbMetricsSource",
    "detect_metrics_source",
]
