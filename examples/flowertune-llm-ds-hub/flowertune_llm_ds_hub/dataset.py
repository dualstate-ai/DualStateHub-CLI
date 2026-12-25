"""Local instruction dataset loading and IID partitioning.

Adapted from Flower's flowertune-llm example:
https://github.com/adap/flower/tree/main/examples/flowertune-llm
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

# Never let datasets fall back to huggingface.co.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from datasets import Dataset, load_dataset

from .hub import resolve_snapshot


def format_example(example: dict[str, Any]) -> dict[str, str]:
    """Render one instruction example as a plain prompt/response text record."""
    response_value = (
        example.get("response")
        or example.get("output")
        or example.get("completion")
        or example.get("code")
    )
    if isinstance(example.get("text"), str) and example["text"].strip() and not response_value:
        return {"text": example["text"]}
    instruction = str(
        example.get("instruction") or example.get("prompt") or example.get("text") or ""
    ).strip()
    context = str(example.get("context") or example.get("input") or "").strip()
    response = str(response_value or "").strip()
    if not instruction and not response:
        raise ValueError("Dataset row has no text, instruction, or response column.")
    context_block = f"### Context:\n{context}\n\n" if context else ""
    text = f"### Instruction:\n{instruction}\n\n{context_block}### Response:\n{response}"
    return {"text": text}


def _dataset_files(
    root: Path, suffixes: tuple[str, ...], split: str, config: str = ""
) -> list[Path]:
    files = [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in suffixes
    ]
    if config:
        config_parts = [part for part in config.strip("/").split("/") if part]
        files = [
            path
            for path in files
            if all(part in path.relative_to(root).parts for part in config_parts)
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
    split_name = (split or "train").strip().lower()
    matching = [path for path in files if split_name in path.name.lower()]
    if matching:
        return matching
    if split_name == "train":
        non_eval = [
            path
            for path in files
            if not any(token in path.name.lower() for token in ("test", "valid", "dev", "eval"))
        ]
        return non_eval or files
    return []


def _to_text_dataset(dataset: Dataset) -> Dataset:
    columns = set(dataset.column_names)
    response_columns = {"response", "output", "completion", "code"}
    if "text" in columns and not (columns & response_columns):
        return dataset.select_columns(["text"])
    return dataset.map(format_example, remove_columns=dataset.column_names)


def load_local_dataset(snapshot_dir: Path, *, split: str = "train", config: str = "") -> Dataset:
    """Load a dataset snapshot stored as parquet, JSON, JSONL, or CSV files."""
    loaders = (
        ("parquet", (".parquet",)),
        ("json", (".jsonl",)),
        ("json", (".json",)),
        ("csv", (".csv",)),
    )
    for builder, suffixes in loaders:
        files = _dataset_files(snapshot_dir, suffixes, split, config)
        if files:
            dataset = load_dataset(
                builder,
                data_files=[str(path) for path in files],
                split="train",
            )
            return _to_text_dataset(dataset)
    requested_split = (split or "train").strip().lower()
    if requested_split != "train":
        raise FileNotFoundError(f"No dataset files for split '{split}' found in '{snapshot_dir}'.")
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


def load_data(
    partition_id: int,
    num_partitions: int,
    dataset_name: str,
    *,
    revision: str = "main",
    split: str = "train",
    seed: int = 42,
) -> Dataset:
    """Load one client's IID partition of the training dataset."""
    snapshot_dir = resolve_snapshot(
        dataset_name,
        repo_type="dataset",
        revision=revision,
        config_key="dataset.name",
    )
    dataset = load_local_dataset(snapshot_dir, split=split)
    return partition_dataset(dataset, partition_id, num_partitions, seed)


def load_eval_data(
    eval_name: str,
    *,
    revision: str = "main",
    config: str = "",
    split: str = "validation",
    samples: int = 64,
    partition_id: int = 0,
    num_partitions: int = 1,
) -> Dataset:
    """Load this client's deterministic shard of a frozen validation dataset."""
    snapshot_dir = resolve_snapshot(
        eval_name,
        repo_type="dataset",
        revision=revision,
        config_key="dataset.eval-name",
    )
    dataset = load_local_dataset(snapshot_dir, split=split, config=config)
    if samples > 0 and len(dataset) > samples:
        dataset = dataset.select(range(samples))
    if num_partitions < 1:
        raise ValueError(f"num_partitions must be at least 1, got {num_partitions}.")
    if not 0 <= partition_id < num_partitions:
        raise ValueError(f"partition_id must be in [0, {num_partitions}), got {partition_id}.")
    if num_partitions == 1:
        return dataset
    base_size, remainder = divmod(len(dataset), num_partitions)
    start = partition_id * base_size + min(partition_id, remainder)
    end = start + base_size + (1 if partition_id < remainder else 0)
    return dataset.select(range(start, end))
