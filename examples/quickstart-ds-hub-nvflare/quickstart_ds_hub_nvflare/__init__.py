"""quickstart_ds_hub_nvflare: NVIDIA FLARE / DualState Hub quickstart example.

Adapted from NVIDIA FLARE 2.9.2 examples/hello-world/hello-pt and
examples/hello-world/hello-huggingface (Apache-2.0):
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-pt
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-huggingface
"""

from __future__ import annotations

import os

# Never let transformers or datasets fall back to huggingface.co.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
