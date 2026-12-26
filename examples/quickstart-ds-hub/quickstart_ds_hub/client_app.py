"""quickstart_ds_hub: A Flower / DualState Hub app.

Adapted from Flower's quickstart-huggingface example:
https://github.com/adap/flower/tree/main/examples/quickstart-huggingface
"""

import json
import warnings

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from transformers import logging

from quickstart_ds_hub.task import get_model, load_data, test_fn, train_fn

warnings.filterwarnings("ignore", category=FutureWarning)
logging.set_verbosity_error()

# Flower ClientApp
app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train the model on local data."""

    # Get this client's dataset partition
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    model_name = context.run_config["model-name"]
    dataset_name = context.run_config["dataset-name"]
    model_revision = context.run_config.get("model-revision", "main")
    dataset_revision = context.run_config.get("dataset-revision", "main")
    max_seq_length = int(context.run_config.get("max-seq-length", 512))
    batch_size = int(context.run_config.get("batch-size", 32))
    epochs = int(context.run_config.get("local-epochs", 1))
    trainloader, _ = load_data(
        partition_id,
        num_partitions,
        model_name,
        dataset_name,
        model_revision=model_revision,
        dataset_revision=dataset_revision,
        max_seq_length=max_seq_length,
        batch_size=batch_size,
    )

    # Load model
    model = get_model(
        model_name,
        model_revision=model_revision,
        num_labels=int(context.run_config.get("num-labels", 2)),
    )

    # Initialize it with the received weights
    arrays = msg.content["arrays"]
    model.load_state_dict(arrays.to_torch_state_dict(), strict=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Train the model on local data
    train_loss, train_accuracy, step_history = train_fn(
        model, trainloader, epochs=epochs, device=device
    )

    # Construct and return reply Message
    model_record = ArrayRecord(model.state_dict())
    metrics = MetricRecord(
        {
            "num-examples": len(trainloader.dataset),
            "train_loss": float(train_loss),
            "train_accuracy": float(train_accuracy),
        }
    )
    content = RecordDict(
        {
            "arrays": model_record,
            "metrics": metrics,
            "config": ConfigRecord(
                {
                    "client-id": f"client-{partition_id}",
                    "step-metrics": json.dumps(step_history),
                }
            ),
        }
    )
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate the model on local data."""

    # Get this client's dataset partition
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    model_name = context.run_config["model-name"]
    dataset_name = context.run_config["dataset-name"]
    model_revision = context.run_config.get("model-revision", "main")
    dataset_revision = context.run_config.get("dataset-revision", "main")
    max_seq_length = int(context.run_config.get("max-seq-length", 512))
    batch_size = int(context.run_config.get("batch-size", 32))
    _, testloader = load_data(
        partition_id,
        num_partitions,
        model_name,
        dataset_name,
        model_revision=model_revision,
        dataset_revision=dataset_revision,
        max_seq_length=max_seq_length,
        batch_size=batch_size,
    )

    # Load model
    model = get_model(
        model_name,
        model_revision=model_revision,
        num_labels=int(context.run_config.get("num-labels", 2)),
    )

    # Initialize it with the received weights
    arrays = msg.content["arrays"]
    model.load_state_dict(arrays.to_torch_state_dict(), strict=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Evaluate the model on local data
    loss, accuracy = test_fn(model, testloader, device=device)

    # Construct and return reply Message
    metrics = MetricRecord(
        {
            "num-examples": len(testloader.dataset),
            "loss": float(loss),
            "accuracy": float(accuracy),
        }
    )
    content = RecordDict(
        {
            "metrics": metrics,
            "config": ConfigRecord({"client-id": f"client-{partition_id}"}),
        }
    )
    return Message(content=content, reply_to=msg)
