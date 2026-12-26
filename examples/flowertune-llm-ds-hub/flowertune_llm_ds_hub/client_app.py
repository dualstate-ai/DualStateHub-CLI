"""flowertune_llm_ds_hub: A Flower / DualState Hub app.

Adapted from Flower's flowertune-llm example:
https://github.com/adap/flower/tree/main/examples/flowertune-llm
"""

from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path

from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

from .dataset import load_data, load_eval_data
from .models import (
    config_bool,
    cosine_annealing,
    get_adapter_state_dict,
    get_model,
    get_tokenizer,
    parse_quantization,
    set_adapter_state_dict,
)

os.environ["TOKENIZERS_PARALLELISM"] = "true"
warnings.filterwarnings("ignore", category=UserWarning)

app = ClientApp()


class _StepHistoryCallback(TrainerCallback):
    def __init__(self) -> None:
        self.rows: list[dict[str, float]] = []

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:
        if not logs:
            return None
        loss = logs.get("loss")
        if isinstance(loss, bool) or not isinstance(loss, (int, float)):
            return None
        loss_value = float(loss)
        if not math.isfinite(loss_value):
            return None
        raw_step = getattr(state, "global_step", None)
        if isinstance(raw_step, int) and raw_step > 0:
            step = raw_step
        else:
            step = len(self.rows) + 1
        row: dict[str, float] = {"step": step, "train_loss": loss_value}
        for key in ("learning_rate", "grad_norm"):
            value = logs.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                number = float(value)
                if math.isfinite(number):
                    row[key] = number
        self.rows.append(row)
        return None


def _model_kwargs(run_config: dict) -> dict:
    return {
        "revision": str(run_config.get("model.revision", "main")),
        "quantization": parse_quantization(run_config.get("model.quantization", 4)),
        "gradient_checkpointing": config_bool(run_config.get("model.gradient-checkpointing"), True),
        "lora_r": int(run_config.get("model.lora.r", 8)),
        "lora_alpha": int(run_config.get("model.lora.alpha", 16)),
        "lora_dropout": float(run_config.get("model.lora.dropout", 0.05)),
        "target_modules": run_config.get("model.lora.target-modules"),
        "use_dora": config_bool(run_config.get("model.lora.use-dora"), False),
        "dtype": run_config.get("model.dtype", "auto"),
    }


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train the LoRA adapter on the client's local data partition."""
    run_config = context.run_config
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    server_round = int(msg.content["config"]["server-round"])
    save_path = Path(str(msg.content["config"]["save-path"]))

    model_name = str(run_config["model.name"])
    seq_length = int(run_config.get("train.seq-length", 512))
    seed = int(run_config.get("train.seed", 42))

    trainset = load_data(
        partition_id,
        num_partitions,
        str(run_config["dataset.name"]),
        revision=str(run_config.get("dataset.revision", "main")),
        split=str(run_config.get("dataset.split", "train")),
        seed=int(run_config.get("dataset.seed", 42)),
    )
    tokenizer = get_tokenizer(
        model_name,
        revision=str(run_config.get("model.revision", "main")),
        max_seq_length=seq_length,
    )
    model = get_model(model_name, **_model_kwargs(run_config))
    set_adapter_state_dict(model, msg.content["arrays"].to_torch_state_dict())

    total_rounds = int(run_config["num-server-rounds"])
    new_lr = cosine_annealing(
        server_round - 1,
        max(total_rounds - 1, 1),
        float(run_config.get("train.learning-rate-max", 2e-4)),
        float(run_config.get("train.learning-rate-min", 1e-6)),
    )
    activation_checkpointing = config_bool(run_config.get("train.activation-checkpointing"), False)
    round_dir = save_path / f"round-{server_round:04d}" / f"client-{partition_id}"
    round_dir.mkdir(parents=True, exist_ok=True)
    training_args = SFTConfig(
        output_dir=str(round_dir),
        dataset_text_field="text",
        max_length=seq_length,
        num_train_epochs=float(run_config.get("train.epochs", 1)),
        max_steps=int(run_config.get("train.max-steps", -1)),
        per_device_train_batch_size=int(run_config.get("train.batch-size", 4)),
        per_device_eval_batch_size=int(run_config.get("train.evaluate-batch-size", 1)),
        gradient_accumulation_steps=int(run_config.get("train.gradient-accumulation-steps", 1)),
        learning_rate=new_lr,
        logging_strategy="steps",
        logging_steps=int(run_config.get("train.logging-steps", 1)),
        save_strategy="no",
        report_to="none",
        bf16=config_bool(run_config.get("train.bf16"), False),
        fp16=False,
        activation_checkpointing=activation_checkpointing,
        activation_checkpointing_kwargs=(
            {"use_reentrant": False} if activation_checkpointing else None
        ),
        dataloader_pin_memory=False,
        lr_scheduler_type="constant",
        shuffle_dataset=True,
        seed=seed + server_round,
        data_seed=seed + server_round,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=trainset,
        processing_class=tokenizer,
    )
    history_callback = _StepHistoryCallback()
    trainer.add_callback(history_callback)
    results = trainer.train()

    model_record = ArrayRecord(get_adapter_state_dict(model))
    metrics = MetricRecord(
        {
            "train_loss": float(results.training_loss),
            "num-examples": len(trainset),
        }
    )
    content = RecordDict(
        {
            "arrays": model_record,
            "metrics": metrics,
            "config": ConfigRecord(
                {
                    "client-id": f"client-{partition_id}",
                    "step-metrics": json.dumps(history_callback.rows),
                }
            ),
        }
    )
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate the received LoRA adapter on this client's frozen validation shard."""
    run_config = context.run_config
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    server_round = int(msg.content["config"]["server-round"])
    save_path = Path(str(msg.content["config"]["save-path"]))
    model_name = str(run_config["model.name"])
    seq_length = int(run_config.get("train.seq-length", 512))

    evalset = load_eval_data(
        str(run_config.get("dataset.eval-name", "google-research-datasets/mbpp")),
        revision=str(run_config.get("dataset.eval-revision", "main")),
        config=str(run_config.get("dataset.eval-config", "full")),
        split=str(run_config.get("dataset.eval-split", "validation")),
        samples=int(run_config.get("dataset.eval-samples", 64)),
        partition_id=partition_id,
        num_partitions=num_partitions,
    )
    if len(evalset) == 0:
        metrics = MetricRecord({"num-examples": 0, "loss": 0.0})
        content = RecordDict(
            {
                "metrics": metrics,
                "config": ConfigRecord({"client-id": f"client-{partition_id}"}),
            }
        )
        return Message(content=content, reply_to=msg)
    tokenizer = get_tokenizer(
        model_name,
        revision=str(run_config.get("model.revision", "main")),
        max_seq_length=seq_length,
    )
    model = get_model(model_name, **_model_kwargs(run_config))
    set_adapter_state_dict(model, msg.content["arrays"].to_torch_state_dict())

    eval_dir = save_path / f"eval-{server_round:04d}" / f"client-{partition_id}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_args = SFTConfig(
        output_dir=str(eval_dir),
        dataset_text_field="text",
        max_length=seq_length,
        per_device_eval_batch_size=int(run_config.get("train.evaluate-batch-size", 1)),
        save_strategy="no",
        report_to="none",
        bf16=config_bool(run_config.get("train.bf16"), False),
        fp16=False,
        dataloader_pin_memory=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=eval_args,
        train_dataset=evalset,
        eval_dataset=evalset,
        processing_class=tokenizer,
    )
    trainer_metrics = trainer.evaluate()
    loss = float(trainer_metrics.get("eval_loss", 0.0))
    metrics = MetricRecord({"num-examples": len(evalset), "loss": loss})
    content = RecordDict(
        {
            "metrics": metrics,
            "config": ConfigRecord({"client-id": f"client-{partition_id}"}),
        }
    )
    return Message(content=content, reply_to=msg)
