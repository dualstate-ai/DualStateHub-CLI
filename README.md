# DualState Hub CLI and Python SDK

`dualstate-hub` is the Python library (`dualstate_hub`) and command line tool
(`ds_hub`) for DualState Hub, a service for publishing and sharing machine learning
models, datasets, container images, and training checkpoints. Search, download,
and upload repositories from Python or the terminal: large files transfer in chunks
that resume if a connection drops, and every file is verified by content digest
before it is used. Training runs group a base model, datasets, participants, and
their checkpoint uploads; the hub stores and relates those artifacts and does not
run training or orchestrate federated learning.

DualState Hub™ is a trade mark. Hugging Face is a trade mark of Hugging Face, Inc.
`dualstate-hub` is an independent project and is not affiliated with or endorsed by
Hugging Face.

## How it works

Two design choices shape the whole client:

- **Repository metadata speaks the Hugging Face Hub API.** Names, revisions, file
  listings, search, and repository settings follow the
  [Hugging Face Hub API](https://huggingface.co/docs/hub/api) conventions, so the
  request and response shapes are familiar to anyone who has used `huggingface_hub`
  or the `hf` CLI. The [migration guide](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/docs/MIGRATING_FROM_HUGGINGFACE_HUB.md)
  maps every concept side by side.
- **File bytes move over the OCI Distribution Spec**, the protocol container
  registries use, published by the [Open Container Initiative](https://opencontainers.org/).
  That is what makes multi-gigabyte artifacts practical: uploads are chunked,
  downloads resume from where they stopped using [HTTP Range requests
  (RFC 9110)](https://datatracker.ietf.org/doc/html/rfc9110#section-14), and every
  file is identified and verified by its [SHA-256](https://en.wikipedia.org/wiki/SHA-2)
  digest. The same digests key the local cache, so identical files are stored once
  (content addressing), and each repository revision can carry signed supply chain
  attestations in the [in-toto](https://in-toto.io/) style, published as
  [OCI 1.1](https://github.com/opencontainers/image-spec) referrers. `ds_hub verify`
  reads that evidence; it is a record of what was measured and signed, not a quality
  or regulatory guarantee.

The client implements both protocols natively in Python. It does not shell out to
`git`, `git-lfs`, `docker`, `oras`, or `crane`, and it never executes anything it
downloads. Container repositories are uploaded and downloaded as artifacts; running
an image locally is a job for a container runtime, not for `ds_hub`.

## Installation

Requires Python 3.11 or later.

```bash
pip install dualstate-hub
```

With [uv](https://docs.astral.sh/uv/):

```bash
uv add dualstate-hub
```

### Standalone binaries (no Python required)

Self-contained `ds_hub` executables are attached to each
[GitHub release](https://github.com/dualstate-ai/DualStateHub-CLI/releases), next to
a `SHA256SUMS` file for verification (`sha256sum -c SHA256SUMS`):

| Asset | Platform |
| :-- | :-- |
| `ds_hub-<version>-arm64` | macOS, Apple Silicon |
| `ds_hub-<version>-linux-amd64` | Linux, x86_64 |
| `ds_hub-<version>-linux-arm64` | Linux, aarch64 |

Notes that matter in practice:

- The macOS artifact carries a Developer ID signature and a notarization ticket, so
  Gatekeeper accepts it on first download.
- The Linux artifacts require **glibc 2.35 or newer**: Debian 12, Ubuntu 22.04, and
  newer. They are built inside `python:3.13-slim-bookworm`.
- One-file binaries extract into `/tmp` at startup. On hardened hosts with a `noexec`
  or read-only `/tmp`, use the `pip` or `uv` installation instead.
- The binaries ship the same command surface as the wheel. Building them from source
  is documented in [docs/PACKAGING.md](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/docs/PACKAGING.md).

## Quickstart

### 1. Search and download, anonymously

Public repositories need no credentials:

```bash
ds_hub search models "embedding" --limit 5
ds_hub download namespace/model-name
```

The download prints the local snapshot path when it finishes. Files are digest
verified as they arrive, and the transfer resumes if interrupted. For a single file
instead of the whole repository:

```bash
ds_hub download namespace/model-name config.json --local-dir ./out
```

### 2. Authenticate for private repositories and uploads

Mint a hub token (`dshub_...`) in the DualState Hub web interface, then:

```bash
ds_hub auth login --token dshub_your_token
ds_hub auth whoami
```

The token is stored in `~/.dualstatehub/credentials.json` with `0600` permissions.
In CI, export `DS_HUB_TOKEN` or pass `--token` instead. The client reads only its own
`DS_HUB_*` environment variables; it never reads `HF_*`, so a Hugging Face login on
the same machine cannot leak into DualState Hub requests.

### 3. Load a downloaded model into your framework

The local cache follows the `huggingface_hub` layout, so `transformers` loads what
`ds_hub` downloaded when the endpoint points at DualState Hub:

```bash
export HF_ENDPOINT="https://registry.dualstate.eu"
python -c "from transformers import AutoModel; AutoModel.from_pretrained('namespace/model-name')"
```

On Apple Silicon with [mlx-lm](https://github.com/ml-explore/mlx-lm), load the
cached snapshot directly:

```bash
snapshot=$(ds_hub download namespace/model-name)
mlx_lm.generate --model "$snapshot" --prompt "Hello"
```

For federated fine-tuning, [`dualstate-fl`](https://github.com/dualstate-ai/DualStateHub-FL)
resolves base models from DualState Hub through this same client.

### 4. Upload files and folders

```bash
ds_hub repo create namespace/model-name --private
ds_hub upload ./my-model namespace/model-name --commit-message "First upload"
ds_hub repo files namespace/model-name --recursive
```

Files transfer concurrently as one commit; files already present under the same
digest are skipped. Add `--repo-type dataset`, `--repo-type container`, or
`--repo-type checkpoint` for the other repository types.

Training runs group participants and their checkpoint repositories. Each
participant pushes a round directory (weights, configs, metrics, logs, diagrams)
into their own namespace; the run members can then read every attached repository:

```bash
ds_hub run frameworks
ds_hub run create --title "SmolLM2 FL" --mode simulation --framework federated \
  --metadata integration=flower \
  --base-model dualstate-ai/smollm2-135m --dataset dualstate-ai/flower-tune
ds_hub run join <run-id>
ds_hub checkpoint push ./round-0001 --run <run-id> --repo <your-namespace>/fl-smollm2-p0 \
  --label round-0001 --metrics ./round-0001/metrics.json
ds_hub checkpoint uploads <your-namespace>/fl-smollm2-p0
```

Checkpoint repositories are uploaded through the API or OCI bridge (raw `git push`
is refused), use append-only `<label>/` upload directories with immutable round
snapshots, and are never indexed in public search or showcased. Pull a specific
round with `ds_hub checkpoint pull <namespace>/<name> --revision round-0001`.
`--framework` takes a catalogue id (`trl`, `pytorch`, `sklearn`, `custom`,
`federated`); the legacy `flower` alias is still accepted and stored as `federated`
with `metadata.integration = "flower"`. Local runs get `upload-NNNNNN` labels by
default while federated/simulation runs get `round-NNNN`; use `--round` / `--step`
for labels such as `site1-round-0001`.

### 5. Check supply chain evidence

```bash
ds_hub verify namespace/model-name
```

This prints the recorded scan status and attestation state for the revision. Use
`--json` for the full payload, including the digest and the signed envelope.

## Python SDK

```python
from dualstate_hub import DualStateApi, ds_hub_download, snapshot_download

# Download a single file into the local cache
config_path = ds_hub_download("namespace/model-name", "config.json")

# Download a full repository snapshot (chunked, resumable, digest verified)
snapshot_dir = snapshot_download("namespace/model-name", revision="main")

# Manage repositories and upload folders
with DualStateApi() as api:
    api.create_repo("namespace/model-name", repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        "./dist",
        "namespace/model-name",
        commit_message="Upload release artifacts",
        delete_patterns="*",
        max_workers=8,
    )

# Training runs and checkpoint rounds (or use CheckpointReporter / the trainer callback)
with DualStateApi() as api:
    run = api.create_training_run(
        title="SmolLM2 FL",
        mode="simulation",
        framework="federated",
        metadata={"integration": "flower"},
    )
    api.join_training_run(run.id)
    upload = api.push_checkpoint(
        run.id,
        local_dir=".",
        repo="namespace/fl-smollm2-p0",
        label="round-0001",
        artifacts={"out/adapter_model.safetensors": "checkpoint", "out/metrics.json": "metric"},
        metrics={"loss": 1.23},
    )
    print(upload.label, [f.path for f in upload.files])
```

### Manual training loops

For hand-written training loops or other frameworks, `CheckpointReporter` in
`dualstate_hub.training` records scalars and uploads `history.csv`,
`summary.json`, a redacted `config.json`, saved files, and declared artifacts; it
is transformer-free and works as a context manager. Call `push_checkpoint` directly
at each round boundary when you want to control the archive yourself:

```python
from pathlib import Path

with DualStateApi() as api:
    run = api.get_training_run(run_id)
    for epoch in range(start_epoch, epochs):
        train_one_epoch(model, loader, optimizer, epoch)
        round_dir = Path(f"./rounds/round-{epoch:04d}")
        save_checkpoint(model, optimizer, round_dir)
        (round_dir / "metrics.json").write_text(
            json.dumps({"loss": last_loss, "epoch": epoch}), encoding="utf-8"
        )
        api.push_checkpoint(
            run.id,
            local_dir=round_dir,
            repo="namespace/fl-smollm2-p0",
            label=f"round-{epoch:04d}",
            artifacts={
                "adapter_model.safetensors": "checkpoint",
                "optimizer.pt": "checkpoint",
                "metrics.json": "metric",
            },
            metrics={"loss": last_loss, "epoch": epoch},
        )
```

Use a fresh label for every round; existing labels are immutable. `push_checkpoint`
writes `run.json` and `<label>/manifest.json` for you and uploads through the
chunked OCI plane.

### Runnable examples

The [`examples/`](https://github.com/dualstate-ai/DualStateHub-CLI/tree/main/examples)
directory is a catalogue of reproducible, entry-level trainers with pinned
dependencies and reference outputs:

- [PyTorch MNIST MLP](https://github.com/dualstate-ai/DualStateHub-CLI/tree/main/examples/pytorch-mnist):
  a 512-unit MLP on the official 60,000/10,000 MNIST split with uploads at
  epochs 2, 5, and 10 (`framework="pytorch"`).
- [scikit-learn digits](https://github.com/dualstate-ai/DualStateHub-CLI/tree/main/examples/sklearn-digits):
  a StandardScaler + SGDClassifier log-loss pipeline on a frozen stratified
  split with portable `skops` snapshots (`framework="sklearn"`).
- [Custom NumPy MNIST MLP](https://github.com/dualstate-ai/DualStateHub-CLI/tree/main/examples/custom-mnist-mlp):
  a two-layer NumPy MLP trained with Adam and saved as `.npz` snapshots
  (`framework="custom"`).

Each of those trainers supports `--dry-run` for a token-free local check.

The directory also includes federated learning apps that load their model,
tokenizer, and dataset snapshots through the DualState Hub SDK:

- [Flower quickstart](https://github.com/dualstate-ai/DualStateHub-CLI/tree/main/examples/quickstart-ds-hub):
  a Flower app that trains a BERT-tiny classifier on an IMDB-style dataset.
- [FlowerTune LLM](https://github.com/dualstate-ai/DualStateHub-CLI/tree/main/examples/flowertune-llm-ds-hub):
  a Flower LoRA SFT app built on `transformers`, `peft`, `trl`, and
  `bitsandbytes` that can push the final global adapter back to the hub.
- [NVIDIA FLARE quickstart](https://github.com/dualstate-ai/DualStateHub-CLI/tree/main/examples/quickstart-ds-hub-nvflare):
  an NVIDIA FLARE simulation that trains a BERT-tiny classifier and can push
  per-round global checkpoints and per-site histories to the hub.

See the
[examples catalogue](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/examples/README.md)
for setup, commands, and reference metrics.

The task-oriented cookbook, including pagination, semantic search, cache management,
and typed exceptions, is in
[docs/PYTHON_SDK_GUIDE.md](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/docs/PYTHON_SDK_GUIDE.md).

## CLI at a glance

```bash
# Repository management
ds_hub repo create namespace/model-name --private
ds_hub repo info namespace/model-name
ds_hub repo files namespace/model-name --recursive
ds_hub repo tag namespace/model-name v1.0
ds_hub repo settings namespace/model-name --no-private --allow-anonymous
ds_hub repo delete-file namespace/model-name weights/old.bin --yes

# Upload and download
ds_hub upload ./dist namespace/model-name --path-in-repo weights --commit-message "Release v1.0" --delete-patterns "*"
ds_hub download namespace/model-name --revision v1.0 --local-dir ./out
ds_hub download namespace/model-name config.json --revision v1.0

# Search, cache, organizations, and evidence
ds_hub search models "embedding" --limit 10
ds_hub search models "embedding" --semantic
ds_hub search containers --limit 10
ds_hub cache scan-cache
ds_hub cache delete-cache --dry-run
ds_hub verify namespace/model-name --json
ds_hub env

# Training runs and checkpoints
ds_hub run frameworks
ds_hub run create --title "SmolLM2 FL" --mode simulation --framework federated
ds_hub run list --scope mine
ds_hub run show <run-id>
ds_hub run join <run-id>
ds_hub checkpoint push ./round-0001 --run <run-id> --label round-0001
ds_hub checkpoint pull namespace/fl-smollm2-p0 --revision round-0001
ds_hub checkpoint uploads namespace/fl-smollm2-p0
```

Every command, flag, `--json` contract, environment variable, and exit code is
documented in
[docs/CLI_REFERENCE.md](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/docs/CLI_REFERENCE.md).

## Hosts

| Host | Role |
| :-- | :-- |
| `https://hub.dualstate.eu` | Web UI and account API |
| `https://registry.dualstate.eu` | Hugging Face compatible registry API and file resolve |
| `https://oci.dualstate.eu` | OCI distribution plane (`/v2/*`, `/token`) |

## Environment variables

| Variable | Description | Default |
| :-- | :-- | :-- |
| `DS_HUB_TOKEN` | Hub token (`dshub_...`) | None |
| `DS_HUB_ENDPOINT` | Registry control plane host root | `https://registry.dualstate.eu` |
| `DS_HUB_OCI` | OCI data plane host | `https://oci.dualstate.eu` |
| `DS_HUB_ACCOUNT_ENDPOINT` | Account plane host | `https://hub.dualstate.eu` |
| `DS_HUB_ACCOUNT_TOKEN` | Session token for account-admin operations | None |
| `DS_HUB_HOME` | Configuration and credentials directory | `~/.dualstatehub` |
| `DS_CACHE_DIR` | Content-addressed cache directory | `~/.dualstatehub/cache` |
| `DS_HUB_OFFLINE` | Disable network access (`1`, `true`, `yes`, `on`) | `false` |

## Documentation

- [Getting started](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/docs/GETTING_STARTED.md):
  a five-minute hands-on tour.
- [Concepts](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/docs/CONCEPTS.md):
  how the hosts, cache, and attestations fit together, with a glossary.
- [Python SDK guide](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/docs/PYTHON_SDK_GUIDE.md):
  task-oriented cookbook.
- [Examples catalogue](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/examples/README.md):
  reproducible PyTorch, scikit-learn, and custom trainers.
- [CLI reference](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/docs/CLI_REFERENCE.md):
  every command and flag.
- [Migrating from Hugging Face Hub](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/docs/MIGRATING_FROM_HUGGINGFACE_HUB.md):
  side-by-side mapping for `huggingface_hub`, the `hf` CLI, `transformers`, and
  `datasets`.
- [Packaging](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/docs/PACKAGING.md):
  building the standalone binaries.
- [Security policy](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/SECURITY.md)
  and [governance](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/GOVERNANCE.md).

## License

Licensed under the [Apache License, Version 2.0](LICENSE), copyright 2026 Massimo
Roberto Scamarcia. See the
[LICENSE](https://github.com/dualstate-ai/DualStateHub-CLI/blob/main/LICENSE) file
included with this distribution.