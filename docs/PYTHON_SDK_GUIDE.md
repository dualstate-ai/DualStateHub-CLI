# Python SDK guide

Task-oriented recipes for the `dualstate_hub` Python library. Every snippet is
written against the public API; the full surface is listed at the end.

DualState Hub™ is a trade mark. Hugging Face is a trade mark of Hugging Face, Inc.
`dualstate-hub` is an independent project and is not affiliated with or endorsed by
Hugging Face.

## Import and authenticate

```python
from dualstate_hub import DualStateApi, ds_hub_download, snapshot_download, login

# One-time login: validates the token against whoami-v2 and stores it
# in ~/.dualstatehub/credentials.json (0600 permissions).
login("dshub_your_token")
```

After logging in, every `DualStateApi()` and convenience call picks the stored
credential up automatically. Precedence is: explicit `token=` argument, then
`DS_HUB_TOKEN`, then the stored credentials file. The library never reads `HF_*`
environment variables.

If you prefer not to store anything, pass the token explicitly:

```python
api = DualStateApi(token="dshub_your_token")
```

Or use it as a context manager so the HTTP client is always closed:

```python
with DualStateApi() as api:
    info = api.repo_info("namespace/model-name")
```

## Download a single file

```python
path = ds_hub_download("namespace/model-name", "config.json")
print(path)  # local file, digest-verified
```

Useful options: `revision="v1.0"`, `repo_type="dataset"`, `local_dir="./out"` (write
outside the cache), `force_download=True`, and `local_files_only=True` (cache-only,
no network).

## Download a whole repository (snapshot)

```python
snap_dir = snapshot_download("namespace/model-name", revision="main")
print(snap_dir)  # directory of digest-verified files
```

Snapshots transfer over the OCI data plane with concurrent workers and resume if
interrupted. Filter with `allow_patterns` and `ignore_patterns`:

```python
snapshot_download(
    "namespace/model-name",
    allow_patterns=["*.safetensors", "*.json"],
    ignore_patterns=["*.msgpack"],
    max_workers=8,
)
```

`local_files_only=True` resolves from the cache and raises `OfflineError` when the
content is not there.

## Load a downloaded model into a framework

The cache uses the `huggingface_hub` layout, so frameworks can load what `ds_hub`
downloaded:

```python
# PyTorch / transformers, pointed at DualState Hub:
# HF_ENDPOINT=https://registry.dualstate.eu python your_script.py
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained("namespace/model-name")
tokenizer = AutoTokenizer.from_pretrained("namespace/model-name")
```

Or load directly from a cached snapshot directory without any endpoint:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained(snapshot_download("namespace/model-name"))
```

See [MIGRATING_FROM_HUGGINGFACE_HUB.md](MIGRATING_FROM_HUGGINGFACE_HUB.md) for the
full `transformers` and `datasets` setup, including Apple `mlx-lm` and `dualstate-fl`.

## Create a repository and upload a folder

```python
with DualStateApi() as api:
    api.create_repo(
        "namespace/model-name",
        repo_type="model",
        private=True,
        exist_ok=True,  # succeed instead of raising ConflictError
    )

    res = api.upload_folder(
        "./dist",
        "namespace/model-name",
        commit_message="Upload release artifacts",
        max_workers=8,  # concurrent file transfers
        delete_patterns=["*.tmp", "logs/*"],  # prune matching remote files first
    )
    print(res["sha"])  # the materialized commit sha
```

`upload_folder` uploads every matching file as one commit: files already present
under the same digest are skipped, `delete_patterns` removes remote files that no
longer exist locally, and `path_in_repo` places the folder under a subdirectory.
Single files use `upload_file(path_or_fileobj, "path/in/repo.bin", repo_id)`.

## List and paginate repositories

```python
with DualStateApi() as api:
    # One page (default limit 50, max 500):
    page = api.list_models(search="embedding", limit=100)

    # Every match, following X-Total-Count across pages:
    for model in api.iter_models(search="embedding"):
        print(model.id, model.downloads)

    # The same iterators exist for datasets and containers:
    api.iter_datasets(...)
    api.iter_containers(...)
```

## Search

```python
with DualStateApi() as api:
    # Hybrid lexical plus semantic search:
    hits = api.search("text to image models", repo_type="model", limit=10)

    # Semantic only, ranked by meaning across cards and READMEs.
    # Rows carry a score; 503 when semantic search is unconfigured.
    semantic = api.semantic_search("text to image models", repo_type="model", limit=10)
```

## Training runs and checkpoints

A training run groups a base model, datasets, members, and one checkpoint repository
per participant. The hub stores and relates these artifacts; it does not run training
or orchestrate federated learning.

```python
from dualstate_hub import DualStateApi

with DualStateApi() as api:
    run = api.create_training_run(
        title="SmolLM2 FL",
        mode="simulation",
        framework="flower",
        base_model={"namespace": "dualstate-ai", "name": "smollm2-135m", "revision": "main"},
        datasets=[{"namespace": "dualstate-ai", "name": "flower-tune"}],
        metadata={"rounds": 20},
    )

    # Each participant joins with their own account, then pushes a round:
    api.join_training_run(run.id)
    upload = api.push_checkpoint(
        run.id,
        local_dir="./run-output",
        repo="alice/fl-smollm2-p0",  # created and attached if missing
        label="round-0003",  # or omit for the next round-NNNN
        artifacts={  # path relative to local_dir -> kind
            "out/adapter_model.safetensors": "checkpoint",
            "out/adapter_config.json": "config",
            "out/metrics.json": "metric",
            "logs/train.log": "log",
            "out/loss.png": "diagram",
        },
        metrics={"loss": 1.23, "mean_token_accuracy": 0.69},
    )
    print(upload.label, upload.repo_id, [f.path for f in upload.files])

    # The coordinator reads the run and each member's uploads:
    detail = api.get_training_run(run.id)
    for repo in detail.repos:
        uploads = api.list_checkpoint_uploads(f"{repo.namespace}/{repo.name}")
        print(repo.name, repo.latestLabel, len(uploads))

    # Pull a specific round:
    api.download_checkpoint("alice/fl-smollm2-p0", revision="round-0003", local_dir="./pull")
```

`push_checkpoint` writes the root `run.json` from the run's refs and a
`<label>/manifest.json` with sha256 and byte counts, attaches the repo to the run,
uploads over the chunked OCI plane at `revision=<label>`, and ensures the label tag.
Raw `git push` is refused for checkpoint repos; upload individual files rather than
tar archives. A refused label or manifest raises `CheckpointManifestError`, and a
missing run raises `TrainingRunNotFound`.

### Transparent trainer callback

Any `transformers.Trainer` (including TRL trainers) can upload automatically through
`DualStateCheckpointCallback`, a `transformers.TrainerCallback` built lazily by a
factory. Install the optional extra with `pip install "dualstate-hub[trainers]"`.

```python
from dualstate_hub.training import DualStateCheckpointCallback

callback = DualStateCheckpointCallback(
    run_id=run.id,
    repo="alice/fl-smollm2-p0",
    label_prefix="round",
)
trainer = SFTTrainer(..., callbacks=[callback])  # any TRL trainer
trainer.train()
```

The callback reads what the trainer logs (`on_log`) and, when `report_to` already
names `wandb` or `trackio`, merges the provider's finalized history through
`WandbMetricsSource` / `TrackioMetricsSource`. It never registers itself as a
`report_to` backend or patches trainer internals. At each round flush (each save
when `upload_on_save=True`, every N steps, every N rounds, or at `on_train_end`) it
uploads the saved checkpoint plus an end-of-run metrics archive:

| File | Kind | Contents |
| :-- | :-- | :-- |
| `history.csv` | `metric` | One row per logged step: step, epoch, and every scalar the trainer/provider emitted. |
| `summary.json` | `metric` | Last/min/max per key, final values, total steps, runtime. |
| `config.json` | `config` | Merged `TrainingArguments`, model config, framework version pins, datasets, with secret-like keys recursively replaced by `<REDACTED>`. |
| `system.jsonl` | `log` | Optional GPU/CPU/VRAM/temperature samples, written only when at least one row carries a resource metric. |
| `train.log` | `log` | Optional trainer log tail when included as an artifact. |

Failures are logged and collected on `callback.errors` without aborting training
unless `fail_on_error=True`; `background=True` submits uploads on a worker thread.
Repeated `fit()` calls start a new round each time.

### Manual training loops

For a hand-written loop or another framework, call `push_checkpoint` at each round
boundary yourself. It writes the manifests, attaches the repository, uploads through
the chunked OCI plane, and creates the immutable round label.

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
            repo="alice/fl-smollm2-p0",
            label=f"round-{epoch:04d}",
            artifacts={
                "adapter_model.safetensors": "checkpoint",
                "optimizer.pt": "checkpoint",
                "metrics.json": "metric",
            },
            metrics={"loss": last_loss, "epoch": epoch},
        )
```

Use a fresh label for every round; existing labels are immutable and never reused.
The local directory does not need `run.json` or a manifest in advance, since
`push_checkpoint` builds them from the run and files it finds.

## Inspect files and revisions

```python
with DualStateApi() as api:
    files = api.list_repo_files("namespace/model-name", revision="main")
    tree = api.list_repo_tree("namespace/model-name", recursive=True)
    refs = api.list_repo_refs("namespace/model-name")  # branches and tags
    info = api.repo_info("namespace/model-name")  # metadata, sha, tags

    api.create_tag("namespace/model-name", "v1.0", revision="main")
    api.create_branch("namespace/model-name", "dev", starting_point="main")
    api.delete_file("weights/old.bin", "namespace/model-name", commit_message="prune old weights")
```

## Verify supply chain evidence

```python
with DualStateApi() as api:
    evidence = api.verify_attestation("namespace/model-name", revision="main")
    # evidence carries the digest, the pipeline status, and the signed
    # attestation envelope when one exists. It is evidence to review,
    # not a quality or regulatory guarantee.
    print(evidence.get("status"))
```

## Manage the local cache

```python
from dualstate_hub import scan_cache, delete_cache

scan = scan_cache()
print(scan.size_on_disk, "bytes across", len(scan.repos), "repositories")
for repo in scan.repos:
    print(repo.repo_id, repo.size_on_disk, "dangling:", repo.dangling_blobs)

# Remove matching repositories by glob (repo_id or cache directory name):
result = delete_cache(pattern="namespace/*")
print("freed", result["freed_bytes"], "bytes")

# No pattern: remove dangling blobs only (safe garbage collection):
delete_cache()
```

## Organizations and token administration

These calls need an account plane session token (`DS_HUB_ACCOUNT_TOKEN`), not a
`dshub_` hub token:

```python
with DualStateApi() as api:
    api.list_orgs()
    api.create_org("acme-labs", name="Acme Labs")
    api.org_members("acme-labs")

    # Hub token administration (the secret is returned once, under "key"):
    tokens = api.list_hub_tokens()
    api.create_hub_token("ci-deploy", scope="write", expires_in_days=90)
    api.revoke_hub_token("<token-id>")
```

## Catch typed exceptions

Every failure maps onto a typed exception under `DualStateHubError`:

```python
from dualstate_hub import (
    AuthError,
    DualStateHubError,
    GatedRepoError,
    OfflineError,
    QuotaExceededError,
    RateLimitError,
    RepositoryNotFoundError,
)

try:
    snapshot_download("namespace/private-model")
except RepositoryNotFoundError:
    # Wrong namespace/name, wrong --repo-type, or a private repo your
    # token cannot see.
    ...
except AuthError:
    # Missing, invalid, or expired credential.
    ...
except GatedRepoError:
    # The repository is gated; request access in the web interface.
    ...
except QuotaExceededError as exc:
    print(exc.resource, exc.period, exc.reset_at)  # plan limits
except RateLimitError as exc:
    print(exc.retry_after)  # seconds the server asked for, when present
except OfflineError:
    # Network was required but DS_HUB_OFFLINE is on, or local_files_only
    # was set and the content is not cached.
    ...
except DualStateHubError as exc:
    # Base class: message, status_code, and the raw httpx response.
    raise
```

The full hierarchy: `DualStateHubError` (base), then `AuthError`,
`RepositoryNotFoundError`, `EntryNotFoundError`, `GatedRepoError`,
`AnonymousDownloadError`, `QuotaExceededError`, `RateLimitError`, `ConflictError`,
`ValidationError`, `UnsupportedFeatureError`, `OfflineError`,
`TrainingRunNotFound` (a `RepositoryNotFoundError`), and
`CheckpointManifestError` (a `ValidationError`).

## Full API surface

`DualStateApi` methods:

| Area | Methods |
| :-- | :-- |
| Auth | `whoami` |
| Repositories | `create_repo` (with `run_id=` for checkpoints), `create_checkpoint_repo`, `delete_repo`, `repo_info`, `repo_metadata`, `update_repo_settings`, `update_repo_card`, `repo_readme` |
| Listing and search | `list_models`, `iter_models`, `list_datasets`, `iter_datasets`, `list_containers`, `iter_containers`, `list_checkpoints`, `iter_checkpoints`, `list_tags`, `search`, `semantic_search` |
| Files and revisions | `list_repo_tree`, `list_repo_files`, `get_paths_info`, `list_repo_refs`, `create_tag`, `delete_tag`, `create_branch`, `delete_branch` |
| Transfer | `upload_file`, `upload_folder`, `delete_file`, `ds_hub_download`, `snapshot_download` |
| Training runs | `create_training_run`, `list_training_runs`, `iter_training_runs`, `get_training_run`, `update_training_run`, `archive_training_run`, `delete_training_run`, `join_training_run`, `leave_training_run`, `training_run_members`, `remove_training_run_member`, `attach_checkpoint_repo`, `detach_checkpoint_repo` |
| Checkpoints | `push_checkpoint`, `list_checkpoint_uploads`, `download_checkpoint` |
| Organizations and account | `list_orgs`, `create_org`, `org_members`, `list_hub_tokens`, `create_hub_token`, `revoke_hub_token` |
| Evidence | `verify_attestation` |

Module-level helpers: `login`, `logout`, `ds_hub_download`, `snapshot_download`,
`scan_cache`, `delete_cache`. Trainer hooks live in `dualstate_hub.training`:
`DualStateCheckpointCallback`, `detect_metrics_source`, `WandbMetricsSource`,
`TrackioMetricsSource`, and `MetricsSource`.

Constructor overrides: `DualStateApi(token=..., endpoint=..., oci_endpoint=...,
hub_endpoint=..., account_token=..., home_dir=..., cache_dir=..., offline=...,
transport=..., warning_handler=...)`. `transport` accepts any `httpx.BaseTransport`,
which is how the test suite injects mock servers.