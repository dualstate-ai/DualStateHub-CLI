"""flowertune_llm_ds_hub: A Flower / DualState Hub app."""

import os

# Never let transformers or datasets fall back to huggingface.co.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
