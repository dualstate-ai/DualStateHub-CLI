"""LoRA model construction and parameter helpers.

Adapted from Flower's flowertune-llm example:
https://github.com/adap/flower/tree/main/examples/flowertune-llm
"""

from __future__ import annotations

import math
import os
from typing import Any

# Never let transformers or datasets fall back to huggingface.co.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from peft.utils import prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from .hub import resolve_snapshot

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def parse_quantization(value: Any) -> int:
    """Return 4, 8, or 0 (no quantization) from a config value."""
    if value is None:
        return 0
    if isinstance(value, bool):
        return 4 if value else 0
    text = str(value).strip().lower()
    if text in {"0", "none", "off", "false", ""}:
        return 0
    if text in {"4", "4bit", "4-bit"}:
        return 4
    if text in {"8", "8bit", "8-bit"}:
        return 8
    raise ValueError(f"model.quantization must be 4, 8, or 0 (no quantization); got {value!r}.")


def config_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Expected a boolean value, got {value!r}.")


def parse_target_modules(value: Any) -> list[str]:
    if value is None:
        return list(TARGET_MODULES)
    if isinstance(value, str):
        modules = [item.strip() for item in value.split(",") if item.strip()]
        return modules or list(TARGET_MODULES)
    return [str(item) for item in value] or list(TARGET_MODULES)


def _accelerator_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _resolve_dtype(value: Any, *, quantized: bool, use_accelerator: bool = False) -> Any:
    default = _accelerator_dtype() if quantized or use_accelerator else torch.float32
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"", "auto"}:
        return default
    if text in _DTYPES:
        return _DTYPES[text]
    raise ValueError(f"model.dtype must be auto, float32, float16, or bfloat16; got {value!r}.")


def build_lora_config(
    *,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_modules: Any = None,
    use_dora: bool = False,
    base_model_name_or_path: str | None = None,
) -> LoraConfig:
    """Build the PEFT LoRA configuration for causal language fine-tuning."""
    return LoraConfig(
        r=int(r),
        lora_alpha=int(alpha),
        lora_dropout=float(dropout),
        task_type="CAUSAL_LM",
        target_modules=parse_target_modules(target_modules),
        use_dora=bool(use_dora),
        base_model_name_or_path=base_model_name_or_path,
    )


def get_tokenizer(
    model_name: str,
    *,
    revision: str = "main",
    max_seq_length: int = 512,
):
    model_dir = resolve_snapshot(
        model_name,
        repo_type="model",
        revision=revision,
        config_key="model.name",
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
        use_fast=True,
        padding_side="right",
        model_max_length=max_seq_length,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def get_model(
    model_name: str,
    *,
    revision: str = "main",
    quantization: Any = 4,
    gradient_checkpointing: bool = True,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_modules: Any = None,
    use_dora: bool = False,
    dtype: Any = "auto",
    allow_accelerator: bool = True,
):
    """Load the base causal LM from a DualState Hub snapshot and wrap it in LoRA."""
    model_dir = resolve_snapshot(
        model_name,
        repo_type="model",
        revision=revision,
        config_key="model.name",
    )
    quant_bits = parse_quantization(quantization)
    use_accelerator = allow_accelerator and torch.cuda.is_available()
    quantization_config = None
    if quant_bits == 4:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=_accelerator_dtype(),
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    elif quant_bits == 8:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)

    load_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "low_cpu_mem_usage": True,
        "dtype": _resolve_dtype(dtype, quantized=quant_bits > 0, use_accelerator=use_accelerator),
        "attn_implementation": "sdpa",
    }
    if use_accelerator:
        load_kwargs["device_map"] = "auto"
    if quantization_config is not None:
        load_kwargs["quantization_config"] = quantization_config

    model = AutoModelForCausalLM.from_pretrained(str(model_dir), **load_kwargs)
    model.config.use_cache = False

    if gradient_checkpointing:
        if quant_bits > 0:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        else:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()

    lora_config = build_lora_config(
        r=lora_r,
        alpha=lora_alpha,
        dropout=lora_dropout,
        target_modules=target_modules,
        use_dora=use_dora,
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.peft_config["default"].base_model_name_or_path = model_name
    return peft_model


def get_adapter_state_dict(model) -> dict[str, torch.Tensor]:
    return get_peft_model_state_dict(model, save_embedding_layers=False)


def set_adapter_state_dict(model, state_dict) -> None:
    set_peft_model_state_dict(model, state_dict)


def cosine_annealing(
    current_round: int,
    total_round: int,
    lrate_max: float = 0.001,
    lrate_min: float = 0.0,
) -> float:
    """Cosine annealing learning rate schedule across federated rounds."""
    if total_round <= 0:
        return float(lrate_max)
    cos_inner = math.pi * current_round / total_round
    return lrate_min + 0.5 * (lrate_max - lrate_min) * (1 + math.cos(cos_inner))
