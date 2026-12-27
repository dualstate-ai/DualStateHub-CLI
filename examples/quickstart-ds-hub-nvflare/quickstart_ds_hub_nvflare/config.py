"""Default configuration for the NVIDIA FLARE quickstart-ds-hub example.

Adapted from NVIDIA FLARE 2.9.2 examples/hello-world/hello-pt and
examples/hello-world/hello-huggingface (Apache-2.0):
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-pt
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-huggingface

Kept stdlib-only so static tests and ``job.py --help`` can import it without
NVFlare installed.
"""

from __future__ import annotations

DEFAULT_CONFIG: dict[str, object] = {
    "num-clients": 2,
    "num-rounds": 5,
    "model-name": "prajjwal1/bert-tiny",
    "model-revision": "main",
    "dataset-name": "stanfordnlp/imdb",
    "dataset-revision": "main",
    "local-epochs": 1,
    "batch-size": 32,
    "max-seq-length": 256,
    "num-labels": 2,
    "gpu-config": "",
    "workspace-root": "/tmp/nvflare/simulation",
    "launch-external-process": False,
    "push-to-hub": False,
    "checkpoint-repo": "",
    "run-title": "NVIDIA FLARE quickstart-ds-hub",
    "run-organization": "",
}
