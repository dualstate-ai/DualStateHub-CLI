"""Server-side NVIDIA FLARE persistor that pushes per-round updates to DualState Hub.

Adapted from NVIDIA FLARE 2.9.2 examples/hello-world/hello-pt and
examples/hello-world/hello-huggingface (Apache-2.0):
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-pt
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-huggingface
"""

from __future__ import annotations

import math
import shutil
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, FLMetaKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.app_common.abstract.model import ModelLearnable
from nvflare.app_common.app_constant import AppConstants, DefaultCheckpointFileName
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.utils.fl_model_utils import FLModelUtils
from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor

from quickstart_ds_hub_nvflare.reporting import (
    CLIENT_ID_KEY,
    DEFAULT_TITLE,
    PRIMARY_METRIC,
    STEP_METRICS_KEY,
    create_reporting,
    repo_ref,
    report_round,
    validate_repo_id,
)


def _as_round(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return None


def _round_from(model: Any, meta: dict[str, Any], fl_ctx: FLContext) -> int | None:
    for candidate in (
        getattr(model, "current_round", None),
        meta.get("current_round"),
        fl_ctx.get_prop(AppConstants.CURRENT_ROUND),
    ):
        round_number = _as_round(candidate)
        if round_number is not None:
            return round_number
    return None


def _context_aborted(fl_ctx: FLContext) -> bool:
    if fl_ctx.get_prop(FLContextKey.FATAL_SYSTEM_ERROR, False):
        return True
    abort_signal = fl_ctx.get_run_abort_signal()
    return bool(abort_signal is not None and getattr(abort_signal, "triggered", False))


class HubPTFileModelPersistor(PTFileModelPersistor):
    """Persistor that reports each aggregated global round to DualState Hub.

    The constructor arguments are serialized into config_fed_server.json by
    NVFlare's job export, so they must stay JSON-serializable.
    """

    _always_serialize_args = (
        "model",
        "allow_numpy_conversion",
        "run_title",
        "checkpoint_repo",
        "run_organization",
        "num_rounds",
        "run_config",
    )

    def __init__(
        self,
        model: Any = None,
        global_model_file_name: str = DefaultCheckpointFileName.GLOBAL_MODEL,
        best_global_model_file_name: str = DefaultCheckpointFileName.BEST_GLOBAL_MODEL,
        allow_numpy_conversion: bool = True,
        run_title: str = DEFAULT_TITLE,
        checkpoint_repo: str = "",
        run_organization: str = "",
        num_rounds: int = 5,
        run_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            model=model,
            global_model_file_name=global_model_file_name,
            best_global_model_file_name=best_global_model_file_name,
            allow_numpy_conversion=allow_numpy_conversion,
        )
        self.run_title = run_title or DEFAULT_TITLE
        self.checkpoint_repo = checkpoint_repo
        self.run_organization = run_organization
        self.num_rounds = int(num_rounds)
        self.run_config = dict(run_config or {})
        if self.checkpoint_repo:
            validate_repo_id(self.checkpoint_repo)
        self._exit_stack: ExitStack | None = None
        self._reporter: Any = None
        self._site_records: dict[int, list[dict[str, Any]]] = {}
        self._aggregate_records: dict[int, dict[str, Any]] = {}

    def handle_event(self, event_type: str, fl_ctx: FLContext) -> None:
        super().handle_event(event_type, fl_ctx)
        if event_type == EventType.START_RUN:
            if _context_aborted(fl_ctx):
                return
            self._start_reporting(fl_ctx)
        elif event_type == AppEventType.AFTER_CONTRIBUTION_ACCEPT:
            self._capture_contribution(fl_ctx)
        elif event_type == AppEventType.AFTER_AGGREGATION:
            self._capture_aggregation(fl_ctx)
        elif event_type == EventType.END_RUN:
            self._close_reporting(fl_ctx)

    def _start_reporting(self, fl_ctx: FLContext) -> None:
        metadata = {
            "integration": "nvflare",
            "example": "quickstart-ds-hub-nvflare",
            "rounds": self.num_rounds,
            "primary_metric": PRIMARY_METRIC,
        }
        config = dict(self.run_config)
        config["run-title"] = self.run_title
        config["checkpoint-repo"] = self.checkpoint_repo
        config["run-organization"] = self.run_organization
        try:
            base_model = repo_ref(
                str(config.get("model-name", "")),
                str(config.get("model-revision", "main")),
                key="model-name",
            )
            dataset_name = str(config.get("dataset-name", ""))
            dataset_revision = str(config.get("dataset-revision", "main"))
            datasets = [repo_ref(dataset_name, dataset_revision, key="dataset-name")]
            self._exit_stack = ExitStack()
            _, self._reporter, _ = create_reporting(
                self._exit_stack,
                config,
                base_model=base_model,
                datasets=datasets,
                metadata=metadata,
            )
        except Exception as exc:
            self._close_reporting(fl_ctx)
            self.system_panic(reason=str(exc), fl_ctx=fl_ctx)

    def _close_reporting(self, fl_ctx: FLContext) -> None:
        stack, self._exit_stack = self._exit_stack, None
        self._reporter = None
        if stack is None:
            return
        try:
            stack.close()
        except Exception as exc:
            self.log_error(fl_ctx, f"Failed to close DualState Hub reporting: {exc}")

    def _capture_contribution(self, fl_ctx: FLContext) -> None:
        if not fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED, True):
            return
        shareable = fl_ctx.get_prop(AppConstants.TRAINING_RESULT)
        peer_ctx = fl_ctx.get_peer_context()
        if shareable is None and peer_ctx is not None:
            shareable = peer_ctx.get_prop(FLContextKey.SHAREABLE)
        if not isinstance(shareable, Shareable):
            return
        try:
            model = FLModelUtils.from_shareable(shareable)
        except Exception as exc:
            self.log_warning(fl_ctx, f"Skipping unreadable client contribution: {exc}")
            return
        meta = dict(model.meta or {})
        round_number = _round_from(model, meta, fl_ctx)
        if round_number is None:
            return
        site_id = ""
        for key in (CLIENT_ID_KEY, FLMetaKey.SITE_NAME, "client_name", "site_name"):
            value = meta.get(key)
            if isinstance(value, str) and value:
                site_id = value
                break
        if not site_id and peer_ctx is not None:
            site_id = peer_ctx.get_identity_name(default="") or ""
        self._site_records.setdefault(round_number, []).append(
            {
                CLIENT_ID_KEY: site_id or AppConstants.CLIENT_UNKNOWN,
                "metrics": dict(model.metrics or {}),
                STEP_METRICS_KEY: meta.get(STEP_METRICS_KEY),
                "weight": meta.get(FLMetaKey.NUM_STEPS_CURRENT_ROUND),
            }
        )

    def _capture_aggregation(self, fl_ctx: FLContext) -> None:
        aggregate = fl_ctx.get_prop(AppConstants.AGGREGATION_RESULT)
        if isinstance(aggregate, Shareable):
            try:
                aggregate = FLModelUtils.from_shareable(aggregate)
            except Exception as exc:
                self.log_warning(fl_ctx, f"Skipping unreadable aggregated result: {exc}")
                return
        if aggregate is None:
            return
        meta = dict(getattr(aggregate, "meta", None) or {})
        round_number = _round_from(aggregate, meta, fl_ctx)
        if round_number is None:
            return
        self._aggregate_records[round_number] = {
            "metrics": dict(getattr(aggregate, "metrics", None) or {}),
            "meta": meta,
        }

    def _write_checkpoint(self, staging: Path) -> None:
        state = self.persistence_manager.to_persistence_dict()["model"]
        torch.save(state, staging / "model.pt")
        config = getattr(self.model, "config", None)
        if config is not None and hasattr(config, "save_pretrained"):
            config.save_pretrained(staging)
            return
        from quickstart_ds_hub_nvflare.task import resolve_snapshot

        model_dir = resolve_snapshot(
            str(self.run_config.get("model-name", "")),
            repo_type="model",
            revision=str(self.run_config.get("model-revision", "main")),
        )
        shutil.copy2(model_dir / "config.json", staging / "config.json")

    def save_model(self, ml: ModelLearnable, fl_ctx: FLContext) -> None:
        super().save_model(ml, fl_ctx)
        if self._reporter is None:
            return
        flare_round = _as_round(fl_ctx.get_prop(AppConstants.CURRENT_ROUND))
        if flare_round is None:
            self.log_warning(fl_ctx, "Skipping DualState Hub report: CURRENT_ROUND is missing")
            return
        sites = self._site_records.pop(flare_round, [])
        aggregate = self._aggregate_records.pop(flare_round, {})
        report_round(
            self._reporter,
            flare_round + 1,
            aggregate.get("metrics", {}),
            sites,
            write_checkpoint=self._write_checkpoint,
            flare_round=flare_round,
        )
