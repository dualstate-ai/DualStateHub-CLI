"""quickstart_ds_hub: A Flower / DualState Hub app.

Adapted from Flower's quickstart-huggingface example:
https://github.com/adap/flower/tree/main/examples/quickstart-huggingface
"""

from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from flwr.app import ArrayRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from quickstart_ds_hub.reporting import (
    PRIMARY_METRIC,
    ReportingFedAvg,
    config_bool,
    create_reporting,
    repo_ref,
    report_round,
)
from quickstart_ds_hub.task import get_model

app = ServerApp()

_as_bool = config_bool


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""
    run_config = context.run_config
    model_name = run_config["model-name"]
    model_revision = run_config.get("model-revision", "main")
    dataset_name = run_config["dataset-name"]
    dataset_revision = run_config.get("dataset-revision", "main")

    # Define model to federate and extract parameters
    model = get_model(
        model_name,
        model_revision=model_revision,
        num_labels=int(run_config.get("num-labels", 2)),
    )
    arrays = ArrayRecord(model.state_dict())

    strategy_kwargs = {
        "fraction_train": run_config["fraction-train"],
        "fraction_evaluate": run_config["fraction-evaluate"],
    }
    num_rounds = int(run_config["num-server-rounds"])
    push_to_hub = _as_bool(run_config.get("push-to-hub", False))

    with ExitStack() as stack:
        on_round = None
        if push_to_hub:
            metadata = {
                "integration": "flower",
                "example": "quickstart-ds-hub",
                "rounds": num_rounds,
                "primary_metric": PRIMARY_METRIC,
            }
            _, reporter, _ = create_reporting(
                stack,
                run_config,
                base_model=repo_ref(model_name, model_revision, key="model-name"),
                datasets=[repo_ref(dataset_name, dataset_revision, key="dataset-name")],
                metadata=metadata,
            )

            def write_checkpoint(directory: Path, round_arrays: ArrayRecord) -> None:
                torch.save(round_arrays.to_torch_state_dict(), directory / "model.pt")
                model.config.save_pretrained(directory)

            def on_round(
                server_round: int,
                round_arrays: Any,
                step_metrics: Any,
                train_metrics: Any,
                eval_metrics: Any,
                node_metrics: Any,
            ) -> None:
                assert reporter is not None
                report_round(
                    reporter,
                    server_round,
                    round_arrays,
                    train_metrics,
                    eval_metrics,
                    write_checkpoint=write_checkpoint,
                    step_metrics=step_metrics,
                    node_metrics=node_metrics,
                )

        strategy = (
            ReportingFedAvg(on_round=on_round, **strategy_kwargs)
            if on_round is not None
            else FedAvg(**strategy_kwargs)
        )
        result = strategy.start(
            grid=grid,
            initial_arrays=arrays,
            num_rounds=num_rounds,
        )

    if _as_bool(run_config.get("save-model", False)):
        # Save final model to disk
        print("\nSaving final model to disk...")
        state_dict = result.arrays.to_torch_state_dict()
        torch.save(state_dict, "final_model.pt")
