"""flowertune_llm_ds_hub: A Flower / DualState Hub app.

Adapted from Flower's flowertune-llm example:
https://github.com/adap/flower/tree/main/examples/flowertune-llm
"""

from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any

from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from .hub import publish_adapter, validate_push_target
from .models import (
    config_bool,
    get_adapter_state_dict,
    get_model,
    set_adapter_state_dict,
)
from .reporting import (
    PRIMARY_METRIC,
    ReportingFedAvg,
    create_reporting,
    repo_ref,
    report_round,
    validate_repo_id,
)

app = ServerApp()


def maybe_push_adapter(adapter_dir: Path, run_config: dict) -> dict | None:
    """Publish the final adapter when push-to-hub is enabled."""
    if not config_bool(run_config.get("push-to-hub"), False):
        return None
    repo_id = str(run_config.get("output-repo", "")).strip()
    upload = publish_adapter(
        adapter_dir,
        repo_id,
        private=config_bool(run_config.get("output-private"), False),
    )
    print(f"Pushed final LoRA adapter to DualState Hub repository {repo_id}")
    print(f"Commit: {upload.get('sha') or upload}")
    return upload


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Run federated LoRA fine-tuning and save (optionally push) the global adapter."""
    run_config = context.run_config
    num_rounds = int(run_config["num-server-rounds"])
    push_to_hub = config_bool(run_config.get("push-to-hub"), False)
    if push_to_hub:
        validate_push_target(str(run_config.get("output-repo", "")))
        explicit_checkpoint_repo = str(run_config.get("checkpoint-repo", "")).strip()
        if explicit_checkpoint_repo:
            validate_repo_id(explicit_checkpoint_repo, key="checkpoint-repo")

    output_root = Path(str(run_config.get("output-dir", "results"))) / datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    model_name = str(run_config["model.name"])
    model_revision = str(run_config.get("model.revision", "main"))
    model = get_model(
        model_name,
        revision=model_revision,
        quantization=0,
        gradient_checkpointing=False,
        lora_r=int(run_config.get("model.lora.r", 8)),
        lora_alpha=int(run_config.get("model.lora.alpha", 16)),
        lora_dropout=float(run_config.get("model.lora.dropout", 0.05)),
        target_modules=run_config.get("model.lora.target-modules"),
        use_dora=config_bool(run_config.get("model.lora.use-dora"), False),
        dtype="float32",
        # The server only holds and saves the global adapter, so keep it on CPU
        # rather than pinning GPU memory for the whole run.
        allow_accelerator=False,
    )
    arrays = ArrayRecord(get_adapter_state_dict(model))

    strategy_kwargs = {
        "fraction_train": float(run_config.get("strategy.fraction-train", 1.0)),
        "fraction_evaluate": float(run_config.get("strategy.fraction-evaluate", 0.0)),
    }

    with ExitStack() as stack:
        on_round = None
        if push_to_hub:
            dataset_name = str(run_config["dataset.name"])
            dataset_revision = str(run_config.get("dataset.revision", "main"))
            eval_name = str(run_config.get("dataset.eval-name", "google-research-datasets/mbpp"))
            eval_revision = str(run_config.get("dataset.eval-revision", "main"))
            metadata = {
                "integration": "flower",
                "example": "flowertune-llm-ds-hub",
                "rounds": num_rounds,
                "primary_metric": PRIMARY_METRIC,
            }
            _, reporter, _ = create_reporting(
                stack,
                run_config,
                base_model=repo_ref(model_name, model_revision, key="model.name"),
                datasets=[
                    repo_ref(dataset_name, dataset_revision, key="dataset.name"),
                    repo_ref(eval_name, eval_revision, key="dataset.eval-name"),
                ],
                metadata=metadata,
            )

            def write_checkpoint(directory: Path, round_arrays: ArrayRecord) -> None:
                set_adapter_state_dict(model, round_arrays.to_torch_state_dict())
                model.save_pretrained(directory, save_embedding_layers=False)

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
            train_config=ConfigRecord({"save-path": str(output_root)}),
            evaluate_config=ConfigRecord({"save-path": str(output_root)}),
        )

    set_adapter_state_dict(model, result.arrays.to_torch_state_dict())
    adapter_dir = output_root / "final-adapter"
    model.save_pretrained(adapter_dir, save_embedding_layers=False)
    print(f"Saved final LoRA adapter to {adapter_dir}")
    maybe_push_adapter(adapter_dir, run_config)
