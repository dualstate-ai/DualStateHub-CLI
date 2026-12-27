"""Model, data, and training helpers for the NVIDIA FLARE quickstart-ds-hub example.

Adapted from NVIDIA FLARE 2.9.2 examples/hello-world/hello-pt and
examples/hello-world/hello-huggingface (Apache-2.0):
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-pt
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-huggingface
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

# Never let transformers or datasets fall back to huggingface.co.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from datasets import load_dataset
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertConfig,
    BertTokenizer,
    BertTokenizerFast,
    DataCollatorWithPadding,
)

from dualstate_hub import (
    AnonymousDownloadError,
    AuthError,
    DualStateHubError,
    RepositoryNotFoundError,
    snapshot_download,
)

_DATA_CACHE: dict[tuple[Any, ...], tuple[DataLoader[Any], DataLoader[Any]]] = {}
_SNAPSHOT_CACHE: dict[tuple[str, str, str], Path] = {}


def resolve_snapshot(repo_id: str, *, repo_type: str, revision: str = "main") -> Path:
    """Download a model or dataset snapshot through the DualState Hub SDK."""
    repo_id = (repo_id or "").strip()
    config_key = "model-name" if repo_type == "model" else "dataset-name"
    if not repo_id:
        raise ValueError(
            f"{config_key} is empty. Pass --{config_key} to job.py or set the default in "
            f"quickstart_ds_hub_nvflare/config.py."
        )
    revision = revision or "main"
    cache_key = (repo_id, repo_type, revision)
    if cache_key in _SNAPSHOT_CACHE:
        return _SNAPSHOT_CACHE[cache_key]
    try:
        path = Path(snapshot_download(repo_id, repo_type=repo_type, revision=revision))
        _SNAPSHOT_CACHE[cache_key] = path
        return path
    except (AuthError, AnonymousDownloadError) as exc:
        raise RuntimeError(
            f"DualState Hub authentication failed for {repo_type} repository '{repo_id}'. "
            "Run `ds_hub auth login --token dshub_...` or export DS_HUB_TOKEN, then retry."
        ) from exc
    except RepositoryNotFoundError as exc:
        raise RuntimeError(
            f"DualState Hub {repo_type} repository '{repo_id}' was not found. Check --{config_key} "
            f"and the config.py default, and verify it with "
            f"`ds_hub repo info {repo_id} --repo-type {repo_type}`."
        ) from exc
    except DualStateHubError as exc:
        raise RuntimeError(
            f"Failed to download DualState Hub {repo_type} repository '{repo_id}': {exc}"
        ) from exc


def _dataset_files(root: Path, suffixes: tuple[str, ...]) -> list[Path]:
    files = [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in suffixes
    ]
    if ".json" in suffixes:
        metadata_names = {
            "config.json",
            "dataset_info.json",
            "dataset_dict.json",
            "metrics.json",
            "all_results.json",
            "eval_results.json",
            "train_results.json",
        }
        files = [path for path in files if path.name.lower() not in metadata_names]
    train_files = [path for path in files if "train" in path.name.lower()]
    return train_files or files


def load_local_dataset(snapshot_dir: Path):
    """Load a dataset snapshot stored as parquet, JSON, JSONL, or CSV files."""
    loaders = (
        ("parquet", (".parquet",)),
        ("json", (".jsonl",)),
        ("json", (".json",)),
        ("csv", (".csv",)),
    )
    for builder, suffixes in loaders:
        files = _dataset_files(snapshot_dir, suffixes)
        if files:
            dataset = load_dataset(
                builder,
                data_files=[str(path) for path in files],
                split="train",
            )
            columns = set(dataset.column_names)
            if "text" not in columns:
                raise ValueError(
                    f"Dataset snapshot '{snapshot_dir}' needs a 'text' column; "
                    f"found columns {sorted(columns)}."
                )
            if "label" in columns:
                dataset = dataset.rename_column("label", "labels")
            elif "labels" not in columns:
                raise ValueError(
                    f"Dataset snapshot '{snapshot_dir}' needs a 'label' column; "
                    f"found columns {sorted(columns)}."
                )
            return dataset.select_columns(["text", "labels"])
    raise FileNotFoundError(
        f"No parquet, JSON, JSONL, or CSV dataset files found in '{snapshot_dir}'."
    )


def partition_dataset(dataset, partition_id: int, num_partitions: int, seed: int = 42):
    """Split a dataset into deterministic IID contiguous chunks."""
    if num_partitions < 1:
        raise ValueError(f"num_partitions must be at least 1, got {num_partitions}.")
    if not 0 <= partition_id < num_partitions:
        raise ValueError(f"partition_id must be in [0, {num_partitions}), got {partition_id}.")
    order = list(range(len(dataset)))
    random.Random(seed).shuffle(order)
    start = len(order) * partition_id // num_partitions
    end = len(order) * (partition_id + 1) // num_partitions
    return dataset.select(order[start:end])


def _is_legacy_bert_config(model_dir: Path) -> bool:
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        return False
    try:
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(config_data, dict) and "model_type" not in config_data


def get_tokenizer(
    model_name: str,
    *,
    model_revision: str = "main",
    max_seq_length: int = 512,
):
    model_dir = resolve_snapshot(model_name, repo_type="model", revision=model_revision)
    try:
        return AutoTokenizer.from_pretrained(
            str(model_dir),
            model_max_length=max_seq_length,
            local_files_only=True,
        )
    except (OSError, ValueError):
        if not (model_dir / "vocab.txt").is_file():
            raise
        # Some mirrored checkpoints ship only vocab.txt and config.json.
        for tokenizer_cls in (BertTokenizerFast, BertTokenizer):
            try:
                return tokenizer_cls.from_pretrained(
                    str(model_dir),
                    model_max_length=max_seq_length,
                    local_files_only=True,
                )
            except (OSError, ValueError):
                continue
        raise


def load_data(
    partition_id: int,
    num_partitions: int,
    model_name: str,
    dataset_name: str = "",
    *,
    model_revision: str = "main",
    dataset_revision: str = "main",
    max_seq_length: int = 512,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    """Load one IID partition of the dataset, split 80/20 into train and eval."""
    cache_key = (
        model_name,
        model_revision,
        dataset_name,
        dataset_revision,
        partition_id,
        num_partitions,
        max_seq_length,
        batch_size,
        seed,
    )
    if cache_key in _DATA_CACHE:
        return _DATA_CACHE[cache_key]

    dataset_dir = resolve_snapshot(dataset_name, repo_type="dataset", revision=dataset_revision)
    dataset = load_local_dataset(dataset_dir)
    partition = partition_dataset(dataset, partition_id, num_partitions, seed)
    partition_train_test = partition.train_test_split(test_size=0.2, seed=seed)

    tokenizer = get_tokenizer(
        model_name, model_revision=model_revision, max_seq_length=max_seq_length
    )

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=max_seq_length)

    partition_train_test = partition_train_test.map(tokenize_function, batched=True)
    partition_train_test = partition_train_test.remove_columns("text")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    trainloader = DataLoader(
        partition_train_test["train"],
        shuffle=True,
        batch_size=batch_size,
        collate_fn=data_collator,
        num_workers=0,
    )
    testloader = DataLoader(
        partition_train_test["test"],
        batch_size=batch_size,
        collate_fn=data_collator,
        num_workers=0,
    )
    result = (trainloader, testloader)
    _DATA_CACHE[cache_key] = result
    return result


def _ensure_contiguous(model):
    """Make parameters and buffers contiguous for NVFlare's torch.save tensor sharing."""
    with torch.no_grad():
        for param in model.parameters():
            if not param.is_contiguous():
                param.data = param.contiguous()
        for buffer in model.buffers():
            if not buffer.is_contiguous():
                buffer.data = buffer.contiguous()
    return model


def get_model(
    model_name: str,
    *,
    model_revision: str = "main",
    num_labels: int = 2,
):
    model_dir = resolve_snapshot(model_name, repo_type="model", revision=model_revision)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir),
            num_labels=num_labels,
            local_files_only=True,
        )
        return _ensure_contiguous(model)
    except (OSError, ValueError):
        if not _is_legacy_bert_config(model_dir):
            raise
        # Some legacy mirrored BERT checkpoints omit model_type from config.json.
        config = BertConfig.from_pretrained(str(model_dir), local_files_only=True)
        config.num_labels = num_labels
        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir),
            config=config,
            local_files_only=True,
        )
        return _ensure_contiguous(model)


class SequenceClassifier:
    """Factory returning a Hugging Face sequence classifier for NVFlare's model spec.

    NVFlare serializes a model config dict as ``{"path": "...", "args": {...}}``
    and instantiates the referenced class server-side. Returning the wrapped
    AutoModel directly from ``__new__`` keeps its ``state_dict`` keys unprefixed.
    """

    def __new__(
        cls,
        model_name: str,
        model_revision: str = "main",
        num_labels: int = 2,
    ):
        return get_model(model_name, model_revision=model_revision, num_labels=num_labels)


def train_fn(net, trainloader, epochs, device) -> tuple[float, float, list[dict[str, float]]]:
    optimizer = AdamW(net.parameters(), lr=5e-5)
    net.train()
    total_loss = 0.0
    correct = 0
    seen = 0
    step = 0
    history: list[dict[str, float]] = []
    for _ in range(epochs):
        for batch in trainloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = net(**batch)
            loss = outputs.loss
            batch_size = len(batch["labels"])
            batch_loss = float(loss.item())
            with torch.no_grad():
                predictions = torch.argmax(outputs.logits, dim=-1)
                batch_correct = int((predictions == batch["labels"]).sum().item())
                batch_accuracy = batch_correct / batch_size if batch_size else 0.0
                total_loss += batch_loss * batch_size
                correct += batch_correct
                seen += batch_size
            step += 1
            history.append(
                {
                    "step": step,
                    "train_loss": batch_loss,
                    "train_accuracy": batch_accuracy,
                }
            )
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
    if seen == 0:
        return 0.0, 0.0, []
    return total_loss / seen, correct / seen, history


def test_fn(net, testloader, device) -> tuple[float, float]:
    net.eval()
    total_loss = 0.0
    correct = 0
    seen = 0
    with torch.no_grad():
        for batch in testloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = net(**batch)
            predictions = torch.argmax(outputs.logits, dim=-1)
            batch_size = len(batch["labels"])
            total_loss += float(outputs.loss.item()) * batch_size
            correct += int((predictions == batch["labels"]).sum().item())
            seen += batch_size
    if seen == 0:
        return 0.0, 0.0
    return total_loss / seen, correct / seen
