"""NVIDIA FLARE Client API training script for the quickstart-ds-hub example.

Adapted from NVIDIA FLARE 2.9.2 examples/hello-world/hello-pt and
examples/hello-world/hello-huggingface (Apache-2.0):
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-pt
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-huggingface
"""

from __future__ import annotations

import argparse
import json
import warnings

import nvflare.client as flare
import torch
from nvflare.apis.fl_constant import FLMetaKey
from transformers import logging

from quickstart_ds_hub_nvflare.task import (
    SequenceClassifier,
    load_data,
    test_fn,
    train_fn,
)


def partition_id_from_site_name(site_name: str, num_partitions: int) -> int:
    suffix = site_name.rsplit("-", 1)[-1] if "-" in site_name else ""
    try:
        partition_id = int(suffix) - 1
    except ValueError:
        partition_id = -1
    if not 0 <= partition_id < num_partitions:
        raise ValueError(
            f"Site name {site_name!r} must match site-<n> with 1 <= n <= {num_partitions} "
            "so the local data partition can be selected."
        )
    return partition_id


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-partitions", type=int, required=True)
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--model-revision", type=str, default="main")
    parser.add_argument("--dataset-name", type=str, required=True)
    parser.add_argument("--dataset-revision", type=str, default="main")
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--num-labels", type=int, default=2)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning)
    logging.set_verbosity_error()

    flare.init()
    site_name = flare.get_site_name()
    partition_id = partition_id_from_site_name(site_name, args.num_partitions)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    trainloader, testloader = load_data(
        partition_id,
        args.num_partitions,
        args.model_name,
        args.dataset_name,
        model_revision=args.model_revision,
        dataset_revision=args.dataset_revision,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
    )
    model = SequenceClassifier(
        model_name=args.model_name,
        model_revision=args.model_revision,
        num_labels=args.num_labels,
    )

    while flare.is_running():
        input_model = flare.receive()
        model.load_state_dict(input_model.params, strict=True)
        model.to(device)

        val_loss, val_accuracy = test_fn(model, testloader, device)
        train_loss, train_accuracy, step_history = train_fn(
            model, trainloader, epochs=args.local_epochs, device=device
        )

        flare.send(
            flare.FLModel(
                params={
                    name: param.detach().cpu().contiguous().clone()
                    for name, param in model.state_dict().items()
                },
                metrics={
                    "train_loss": float(train_loss),
                    "train_accuracy": float(train_accuracy),
                    "val_loss": float(val_loss),
                    "val_accuracy": float(val_accuracy),
                },
                meta={
                    FLMetaKey.NUM_STEPS_CURRENT_ROUND: len(trainloader.dataset),
                    "client-id": site_name,
                    "step-metrics": json.dumps(step_history),
                },
            )
        )


if __name__ == "__main__":
    main()
