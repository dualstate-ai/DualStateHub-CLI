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

The hub publishes a static training framework catalogue; fetch it before choosing
`framework` so request payloads stay aligned with the server:

```python
with DualStateApi() as api:
    for entry in api.list_training_frameworks():
        print(entry["id"], entry["name"])
        for integration in entry.get("integrations", []):
            print(" ", integration["id"], integration["name"])
```

Catalogue ids are `trl` (Hugging Face transformers + TRL), `pytorch`, `sklearn`
(display `scikit-learn`), `custom`, and `federated` (nested `flower` and `nvflare`
integrations). The legacy `flower` framework id is accepted as a write alias: the
server stores `framework = "federated"` and sets `metadata.integration = "flower"`.
`mode` (`local`, `simulation`, `federated`) is the authoritative training topology;
existing production runs are discarded, so stored payloads are not normalized.

```python
from dualstate_hub import DualStateApi

with DualStateApi() as api:
    run = api.create_training_run(
        title="SmolLM2 FL",
        mode="simulation",
        framework="federated",
        base_model={"namespace": "dualstate-ai", "name": "smollm2-135m", "revision": "main"},
        datasets=[{"namespace": "dualstate-ai", "name": "flower-tune"}],
        metadata={"rounds": 20, "integration": "flower"},
    )

    # Each participant joins with their own account, then pushes a round:
    api.join_training_run(run.id)
    upload = api.push_checkpoint(
        run.id,
        local_dir="./run-output",
        repo="alice/fl-smollm2-p0",  # created and attached if missing
        label="round-0003",  # or omit for the mode-aware next label
        round=3,
        step=1200,
        artifacts={  # path relative to local_dir -> kind
            "out/adapter_model.safetensors": "checkpoint",
            "out/adapter_config.json": "config",
            "out/metrics.json": "metric",
            "logs/train.log": "log",
            "out/loss.png": "diagram",
        },
        metrics={"train_loss": 1.23, "val_loss": 0.21, "val_accuracy": 0.91},
        primary_metric="val_accuracy",
        metric_meta={
            "val_loss": {
                "label": "Validation loss",
                "role": "loss",
                "split": "val",
                "direction": "lower",
            }
        },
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

When `label` is omitted, `push_checkpoint` picks the next `round-NNNN` only for
`mode="federated"` and `mode="simulation"` runs, and the next `upload-NNNNNN` for
`mode="local"` runs. Existing labels are immutable and never reused; pushing an
existing label is refused with a 409 conflict. Pass `round=` / `step=` (or `--round`
/ `--step` on the CLI) when the label itself does not encode them, such as a
site-suffixed label `site1-round-0001`, so `manifest.round` and `manifest.step`
still drive ordering in the hub UI.

### Metric contract

Every upload manifest may carry two optional fields besides `metrics`:
`primary_metric` (a non-empty string up to 128 characters with no control
characters) and `metric_meta` (up to 64 entries / 16 KiB mapping a metric key to
optional `label`, `role`, `split`, and `direction`). Old manifests stay valid,
the SDK omits unset or empty values, and `metric_meta` is never redacted.
`CheckpointUpload`, `build_upload_manifest`, `stage_checkpoint_upload`,
`push_checkpoint`, `CheckpointReporter`, `DualStateCheckpointCallback` and
`ds_hub checkpoint push` all accept or expose these fields.

Keep canonical metric keys stable across frameworks so runs compare and
aggregate cleanly: `train_loss`, `val_loss`, `train_accuracy`, `val_accuracy`,
plus `val_macro_f1`, `val_r2`, `val_mse` or `val_log_loss` where useful. Declare
`primary_metric` explicitly; use `metric_meta` only when a key needs a friendly
label or a role the curated vocabulary does not infer (for example mapping a
custom key to a `val`-split `loss`). Non-numeric manifest metrics are shown as
plain values and never selected as primary or charted.

Flower and NVIDIA FLARE use this same interface; the hub has no
provider-specific UI branching:

```python
# Flower participant (simulation): explicit round and canonical metric contract
with CheckpointReporter(
    api,
    run_id=run.id,
    repo="alice/flower-site1",
    framework="federated",
    mode="simulation",
    primary_metric="val_accuracy",
) as reporter:
    reporter.log(
        {"train_loss": 1.1, "val_loss": 0.8, "val_accuracy": 0.86},
        step=500,
        epoch=1,
    )
    reporter.save(files="./round-0001", round=1, step=500)

# NVIDIA FLARE site: FLARE rounds are 0-based, hub labels are 1-based;
# metric_meta labels the log-loss key and the viewer still parses FLARE's
# native metrics_summary.json / round_metrics.jsonl when they are listed and
# history.csv / summary.json are absent.
with CheckpointReporter(
    api,
    run_id=run.id,
    repo="alice/flare-site1",
    framework="federated",
    mode="federated",
    label_prefix="round",
    primary_metric="val_accuracy",
    metric_meta={
        "val_log_loss": {
            "label": "Validation log loss",
            "role": "loss",
            "split": "val",
            "direction": "lower",
        }
    },
) as reporter:
    reporter.log(
        {"train_loss": 0.7, "val_log_loss": 0.9, "val_accuracy": 0.87},
        step=200,
        epoch=2,
    )
    reporter.save(files="./round-0002", round=flare_round + 1, step=200)
```

### Transparent trainer callback

Any `transformers.Trainer` (including TRL trainers) can upload automatically through
`DualStateCheckpointCallback`, a `transformers.TrainerCallback` built lazily by a
factory. Install the optional extra with `pip install "dualstate-hub[trainers]"`.

```python
from dualstate_hub.training import DualStateCheckpointCallback

callback = DualStateCheckpointCallback(
    run_id=run.id,
    repo="alice/fl-smollm2-p0",
)
trainer = SFTTrainer(..., callbacks=[callback])  # any TRL trainer
trainer.train()
```

The callback wraps `CheckpointReporter`. `label_prefix` defaults from the run mode
(`round` for federated/simulation, `upload` for local) instead of hardcoding
`round`; when it creates a run automatically it defaults `framework="trl"` unless
`framework` or `metadata["framework"]` is supplied. The callback reads what the
trainer logs (`on_log`) and, when `report_to` already names `wandb` or `trackio`,
merges the provider's finalized history through `WandbMetricsSource` /
`TrackioMetricsSource`. It never registers itself as a `report_to` backend or
patches trainer internals. At each round flush (each save when `upload_on_save=True`,
every N steps, every N rounds, or at `on_train_end`) it uploads the saved checkpoint
plus an end-of-run metrics archive:

| File | Kind | Contents |
| :-- | :-- | :-- |
| `history.csv` | `metric` | One row per logged step: step, epoch, and every scalar the trainer/provider emitted. |
| `summary.json` | `metric` | Last/min/max per key, final values, total steps, runtime. |
| `config.json` | `config` | Merged `TrainingArguments`, model config, framework version pins, datasets, with credential-like keys (including camelCase and plural forms) and credential-shaped values replaced by `<REDACTED>`. Model and training parameters that only mention tokens (`image_token_index`, `max_new_tokens`, `tokenizer_class`, ...) are preserved; `hub_token` and other secret-bearing parameters are redacted. |
| `system.jsonl` | `log` | Optional GPU/CPU/VRAM/temperature samples, written only when at least one row carries a resource metric; root-only. |
| `nodes/<node-id>/history.csv` | `metric` | Optional per-participant history recorded with `CheckpointReporter.log_node()`; same schema as root `history.csv`, steps restart at 1 each round. Root `history.csv` remains the aggregate curve. |
| `nodes/<node-id>/summary.json` | `metric` | Optional per-node last/min/max summary; explicitly declared `metric` even though `.json` defaults to `config`. |
| `train.log` | `log` | Written from `CheckpointReporter.save(log_text=...)`; the callback only includes a log if you declare it in `artifacts` (it then lands under `extra/`). UTF-8 text uploaded with kind `log` has credential patterns replaced by `<REDACTED>` before staging. |

`saved/` (the checkpoint directory copied from `files=`) and `extra/` (declared
`artifacts`) are otherwise copied byte for byte, so binary weights are never
content-scanned. Two boundaries keep credentials out of the saved checkpoint
directory: files named like credentials (`training_args.bin`, `.env`, `.env.*`,
`.netrc`, `.git-credentials`, `.htpasswd`, `credentials.json`, `secrets.json`,
`id_rsa*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`) are skipped with a warning, and
`training_args.bin` is dropped because `transformers.Trainer` pickles the raw
`hub_token` into it.

Failures are logged and collected on `callback.errors` without aborting training
unless `fail_on_error=True`; `background=True` submits uploads on a worker thread.
Repeated `fit()` calls start a new round each time.

### Generic reporter (`CheckpointReporter`)

`CheckpointReporter` is the transformer-free helper for plain PyTorch,
scikit-learn, federated runtimes, and custom trainers. It records scalar metrics,
stages `history.csv`, `summary.json`, a redacted `config.json` and optional
`system.jsonl`/`train.log`, copies saved files and declared artifacts, and calls
`push_checkpoint`. Use it as a context manager so background uploads are joined
on exit.

```python
from dualstate_hub.training import CheckpointReporter

with DualStateApi() as api:
    run = api.create_training_run(title="Run", mode="local", framework="pytorch")
    with CheckpointReporter(
        api,
        run_id=run.id,
        repo="alice/pytorch-run",
        framework="pytorch",
        mode="local",
        metadata={"title": "Run"},
        background=True,
    ) as reporter:
        reporter.log({"loss": 1.2}, step=100, epoch=1)
        reporter.save(files="./epoch-1", round=1, step=100)
```

Key arguments and methods:

- `api`, `run_id`, `repo`, `namespace`, `metadata`, `config`, `artifacts`,
  `metrics_source`, `primary_metric`, `metric_meta`, `fail_on_error`,
  `background`, plus first-class `framework` and `mode`.
- `label_prefix`: `None` by default and resolved from the run mode (`round` for
  federated/simulation, `upload` for local). When unset, `save()` lets
  `push_checkpoint` pick the next mode-aware label; with an explicit prefix the
  reporter computes the next `<prefix>-NNNN` from existing uploads.
- `log(scalars, step=None, epoch=None)` buffers finite numeric scalars; `step`
  auto-increments when omitted.
- `log_node(node_id, scalars, step=None, epoch=None)` buffers one participant's
  curve (`node_id` matches `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$` with no `..`;
  case-insensitive duplicates within a round are rejected). Node buffers and
  step counters are independent of root `log()`, omitted node steps
  auto-increment from 1, and `begin()` resets both. `save()` writes
  `nodes/<node-id>/history.csv` (same `step,epoch,<scalars>` schema) and
  `nodes/<node-id>/summary.json`, declaring both as kind `metric` in the upload
  manifest; root `history.csv`, `summary.json`, `manifest.metrics` and
  `system.jsonl` remain aggregate/root-only. The reporter never auto-aggregates
  node rows into the root curve — the caller/strategy owns weighting. If you
  write node files with raw `push_checkpoint` instead, declare them in
  `artifacts={"nodes/<node-id>/summary.json": "metric", ...}` because `.json`
  otherwise defaults to kind `config`.
- `save(files=None, *, label=None, round=None, step=None, metrics=None,
  config=None, log_text=None, primary_metric=None, metric_meta=None)` uploads one
  archive; `files` may be a directory or list of paths copied under `saved/`.
  Every save passes the reporter's `primary_metric` and `metric_meta`, with
  optional per-save overrides.
- `finish()` joins pending background uploads and releases the worker thread;
  `__enter__`/`__exit__` call it automatically.
- Failures are logged and appended to `reporter.errors` unless
  `fail_on_error=True`.

### PyTorch recipe

```python
from pathlib import Path
from dualstate_hub import DualStateApi
from dualstate_hub.training import CheckpointReporter

with DualStateApi() as api:
    run = api.create_training_run(title="ResNet fine-tune", mode="local", framework="pytorch")
    out = Path("./out")
    out.mkdir(exist_ok=True)
    with CheckpointReporter(
        api,
        run_id=run.id,
        repo="alice/resnet-run",
        framework="pytorch",
        mode="local",
    ) as reporter:
        for epoch in range(epochs):
            loss = train_one_epoch(model, loader, optimizer)
            reporter.log(
                {"loss": loss, "lr": scheduler.get_last_lr()[0]}, step=global_step, epoch=epoch
            )
            torch.save(
                {"model": model.state_dict(), "optimizer": optimizer.state_dict()},
                out / f"epoch-{epoch:03d}.pt",
            )
            reporter.save(files=out, round=epoch, step=global_step)
```

### scikit-learn recipe

`skops` is the portable scikit-learn artifact format; ONNX is a good serving export
and JSON is practical for model parameters, feature names, config, and metrics.
Use one of those where practical.

```python
import json
from pathlib import Path
import skops.io as sio
from dualstate_hub import DualStateApi
from dualstate_hub.training import CheckpointReporter

with DualStateApi() as api:
    run = api.create_training_run(title="Churn model", mode="local", framework="sklearn")
    out = Path("./model-out")
    out.mkdir(exist_ok=True)
    classifier = fit_model(X_train, y_train)
    sio.dump(classifier, out / "model.skops")
    (out / "model_config.json").write_text(
        json.dumps({"features": list(features)}), encoding="utf-8"
    )
    with CheckpointReporter(
        api, run_id=run.id, repo="alice/churn-run", framework="sklearn", mode="local"
    ) as reporter:
        reporter.log({"accuracy": accuracy, "f1": f1}, step=1, epoch=1)
        reporter.save(files=out, metrics={"accuracy": accuracy, "f1": f1})
```

`.joblib`, `.pkl`, `.pickle`, `.skops`, and `.onnx` default to the `checkpoint`
kind. `.skops` and `.onnx` are not content-scan targets; plain pickle streams and
PyTorch `.pt` state dictionaries are walked by the pickle scanner and settle
`safe` or `unsafe`. A real `joblib.dump` of a fitted scikit-learn pipeline embeds
raw NumPy array buffers between pickle chunks, so the walker stops early as a
partial read and the repository settles `unscanned`; compressed joblib is not a
safe substitute. Prefer skops, ONNX, or JSON for repositories that should reach
`safe`, and check the repository security state after any pickle-based upload.

### Custom trainers

Any trainer or language can upload with the reporter or directly with
`push_checkpoint` / `ds_hub checkpoint push`. Keep the framework immutable and put
free-form trainer identity in `metadata.trainer` and `metadata.framework_version`.

```python
with DualStateApi() as api:
    run = api.create_training_run(
        title="Custom trainer",
        mode="local",
        framework="custom",
        metadata={"trainer": "our-trainer", "framework_version": "1.4.0"},
    )
    with CheckpointReporter(
        api, run_id=run.id, repo="alice/custom-run", framework="custom", mode="local"
    ) as reporter:
        reporter.log({"loss": loss}, step=step)
        reporter.save(files="./out", step=step)
```

```bash
ds_hub checkpoint push ./out --run RUN_ID --repo alice/custom-run --step 1000
```

### Runnable examples

The [`examples/`](../examples/README.md) directory holds a reproducible catalogue
of complete trainers with pinned dependencies, exact commands, and measured
reference outputs:

| Example | Framework id | What it demonstrates |
| :-- | :-- | :-- |
| [`pytorch-mnist`](../examples/pytorch-mnist/README.md) | `pytorch` | 512-unit MLP on the official 60,000/10,000 MNIST split, uploads at epochs 2, 5, and 10 |
| [`sklearn-digits`](../examples/sklearn-digits/README.md) | `sklearn` | StandardScaler + SGDClassifier log-loss on a frozen digits split, portable `skops` snapshots |
| [`custom-mnist-mlp`](../examples/custom-mnist-mlp/README.md) | `custom` | Two-layer NumPy MLP with Adam, `.npz` snapshots, and the pinned `custom` dependency group |

Each script supports `--dry-run` to train and print metrics without a token, and
`--organization`, `--repo`, and `--run-id` to target a specific run or namespace.
The catalogue covers the full checkpoint layout, mode-aware local labels, and
scanner notes for scikit-learn artifacts.

### Federated recipes

Federated runs use `framework="federated"` and `mode="simulation"` (federated
simulation) or `mode="federated"`. The same upload contract applies: each runtime
pushes per-round archives with immutable labels. The hub stores and relates the
checkpoint archives and metrics; it does not schedule or orchestrate the rounds.

#### Flower

```python
with DualStateApi() as api:
    run = api.create_training_run(
        title="SmolLM2 FL",
        mode="simulation",
        framework="federated",
        metadata={"integration": "flower"},
    )
    with CheckpointReporter(
        api,
        run_id=run.id,
        repo="alice/fl-smollm2-p0",
        framework="federated",
        mode="simulation",
        background=True,
    ) as reporter:
        for round_id in range(rounds):
            fit_flower_client()
            reporter.log({"loss": loss}, step=round_id + 1, epoch=round_id + 1)
            reporter.save(files=f"./round-{round_id:04d}", round=round_id + 1)
```

With `background=True` uploads stay off the training critical path: a hub outage
is recorded in `reporter.errors` instead of aborting the round. Labels are
immutable; a repeated label is refused with a 409, so use a fresh `round-NNNN`
per round or one checkpoint repository per participant/site.

To keep both the aggregate curve and each participant's curve in one upload,
call `reporter.log_node(f"client-{node_index}", scalars, step=step, epoch=round_id + 1)`
alongside `reporter.log(...)`. `CheckpointReporter.save()` emits
`<label>/nodes/<node-id>/history.csv` and `<label>/nodes/<node-id>/summary.json`
as kind `metric`, while root `history.csv` stays the aggregate mean. The same
layout works for Flower, NVIDIA FLARE, and custom federated loops; FLARE's
one-repository-per-site layout also remains valid (the Hub uses repository
identity as the participant when no node files are present).

#### NVIDIA FLARE

FLARE's Client API (`import nvflare.client as flare`) exposes `flare.init()`,
`flare.receive()` / `flare.send(FLModel(...))`, and `input_model.current_round`,
which is 0-based by default while hub labels such as `round-0001` are 1-based.
Record `flare_round` in `config` and map the label explicitly:

```python
import nvflare.client as flare
from pathlib import Path
from dualstate_hub import DualStateApi
from dualstate_hub.training import CheckpointReporter

flare.init()
with DualStateApi() as api:
    run = api.create_training_run(
        title="FLARE site1",
        mode="simulation",
        framework="federated",
        metadata={"integration": "nvflare"},
    )
    with CheckpointReporter(
        api,
        run_id=run.id,
        repo="alice/site1-flare",  # one checkpoint repo per site
        framework="federated",
        mode="simulation",
        background=True,
    ) as reporter:
        while flare.is_running():
            input_model = flare.receive()
            flare_round = input_model.current_round  # 0-based
            loss = train_local(input_model.params)
            out = Path(f"./round-{flare_round}")
            out.mkdir(exist_ok=True)
            torch.save(model.state_dict(), out / "model.pt")
            reporter.log({"loss": loss}, step=flare_round + 1, epoch=flare_round + 1)
            reporter.save(
                files=out,
                label=f"site1-round-{flare_round + 1:04d}",  # 1-based hub label
                round=flare_round + 1,
                config={"flare_round": flare_round},
            )
            flare.send(flare.FLModel(params=..., metrics={"loss": loss}))
```

FLARE caveats:

- Multiple FLARE sites pushing the same repository and label collide because
  labels are immutable and overwrite is refused. Use one checkpoint repository
  per site, site-suffixed labels such as `site1-round-0001` with explicit
  `round=` / `--round` (so `manifest.round` still orders the hub timeline), or a
  single server-side uploader.
- The hub viewer reads `<label>/history.csv` and `summary.json`; when both are
  absent it also parses FLARE's native `metrics_summary.json` and
  `round_metrics.jsonl` if those files are listed in the upload manifest or
  repository tree. The reporter writes hub-compatible files; list the FLARE files
  as metric artifacts when you also want them parsed.
- Default FLARE recipes (`PTFileModelPersistor`) overwrite `FL_global_model.pt`
  every round instead of keeping immutable per-round global checkpoints. Start
  with client-local per-round uploads or the downloaded final artifacts, and use
  a server-side custom persistor or event listener to snapshot the global model
  each round and call `push_checkpoint` from the server job when per-round global
  archives are required.
- `nvflare.client.hf.patch(trainer)` can save Hugging Face trainer checkpoints
  under the trainer output directory, but it does not support DeepSpeed/FSDP or
  `load_best_model_at_end=True`, allows one patched trainer per process, and
  rotates files under `save_total_limit`; upload each round before rotation.

For a complete server-side uploader reference, see
[`examples/quickstart-ds-hub-nvflare`](../examples/quickstart-ds-hub-nvflare/README.md).
It runs an NVIDIA FLARE 2.9.2 `FedAvgRecipe` simulation with a classic Client API
loop and a custom `PTFileModelPersistor`, so there is no per-site reporter:

- `--push-to-hub` creates a federated `simulation` run on `START_RUN` with
  metadata `{"integration": "nvflare", "example": "quickstart-ds-hub-nvflare"}`.
- The persistor captures accepted client contributions and the aggregated
  global model on NVFlare events, then in `save_model()` logs the root curve
  (mean of per-site local steps, with aggregated `val_loss`/`val_accuracy` on
  the final step) and per-site `nodes/site-<n>/history.csv` curves through
  `CheckpointReporter`.
- FLARE round `r` (0-based) maps to hub round and label `round-{r + 1:04d}`;
  the checkpoint config records `flare_round: r`.
- Each round stages `model.pt` (aggregated state dict) and `config.json`, and
  `fail_on_error=True` keeps upload failures visible.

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

## Gated repositories and content reporting

Public `model`, `dataset`, and `space` repositories can require terms acceptance
(`gated="auto"`) or reviewer approval (`gated="manual"`):

```python
with DualStateApi() as api:
    # Create or update gating without disturbing other settings:
    api.create_repo("namespace/gated-model", gated="manual")
    api.update_repo_settings("namespace/gated-model", gated="auto")

    # Filter catalog listings by gated status:
    gated_models = api.list_models(gated=True)

    # Requester workflow:
    api.request_access(
        "namespace/gated-model",
        accepted_terms=True,
        fields={"organization": "Acme Research"},
    )
    mine = api.my_access_requests()
    api.withdraw_access_request("namespace/gated-model")

    # Reviewer workflow (owner, org admin, or instance admin):
    pending = api.list_access_requests("namespace/gated-model", status="pending")
    for req in pending:
        print(req.user.user, req.user.email, req.status)
    api.accept_access_request("namespace/gated-model", "alice")
    api.reject_access_request(
        "namespace/gated-model", "bob", rejection_reason="Incomplete affiliation"
    )
    api.cancel_access_request("namespace/gated-model", "bob")
    api.grant_access("namespace/gated-model", "carol")

    # Report a repository for policy, safety, or compliance review:
    receipt = api.report_repo(
        "namespace/problem-model",
        category="license_violation",
        description="Redistributes restricted weights without required attribution.",
        evidence_urls=["https://example.org/license"],
    )
    print(receipt["reportId"], receipt["status"])
```

## Catch typed exceptions

Every failure maps onto a typed exception under `DualStateHubError`:

```python
from dualstate_hub import (
    AuthError,
    DisabledRepoError,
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
    # The repository is gated; request access on the web page or via
    # api.request_access(...) / ds_hub repo access request.
    ...
except DisabledRepoError:
    # The repository has been disabled due to moderation or takedown.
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
`DisabledRepoError`, `AnonymousDownloadError`, `QuotaExceededError`,
`RateLimitError`, `ConflictError`, `ValidationError`,
`UnsupportedFeatureError`, `OfflineError`, `TrainingRunNotFound` (a
`RepositoryNotFoundError`), and `CheckpointManifestError` (a `ValidationError`).

## Full API surface

`DualStateApi` methods:

| Area | Methods |
| :-- | :-- |
| Auth | `whoami` |
| Repositories | `create_repo` (with `run_id=` for checkpoints, `gated=`/`gated_config=` for gated repos), `create_checkpoint_repo`, `delete_repo`, `repo_info`, `repo_metadata`, `update_repo_settings`, `update_repo_card`, `repo_readme` |
| Gated access & reports | `request_access`, `withdraw_access_request`, `my_access_requests`, `list_access_requests`, `accept_access_request`, `reject_access_request`, `cancel_access_request`, `grant_access`, `report_repo` |
| Listing and search | `list_models`, `iter_models`, `list_datasets`, `iter_datasets`, `list_containers`, `iter_containers`, `list_checkpoints`, `iter_checkpoints`, `list_tags`, `search`, `semantic_search` |
| Files and revisions | `list_repo_tree`, `list_repo_files`, `get_paths_info`, `list_repo_refs`, `create_tag`, `delete_tag`, `create_branch`, `delete_branch` |
| Transfer | `upload_file`, `upload_folder`, `delete_file`, `ds_hub_download`, `snapshot_download` |
| Training runs | `list_training_frameworks`, `create_training_run`, `list_training_runs`, `iter_training_runs`, `get_training_run`, `update_training_run`, `archive_training_run`, `delete_training_run`, `join_training_run`, `leave_training_run`, `training_run_members`, `remove_training_run_member`, `attach_checkpoint_repo`, `detach_checkpoint_repo` |
| Checkpoints | `push_checkpoint` (with `round=`/`step=`), `list_checkpoint_uploads`, `download_checkpoint` |
| Organizations and account | `list_orgs`, `create_org`, `org_members`, `list_hub_tokens`, `create_hub_token`, `revoke_hub_token` |
| Evidence | `verify_attestation` |

Module-level helpers: `login`, `logout`, `ds_hub_download`, `snapshot_download`,
`scan_cache`, `delete_cache`. Trainer hooks live in `dualstate_hub.training`:
`CheckpointReporter`, `DualStateCheckpointCallback`, `detect_metrics_source`,
`WandbMetricsSource`, `TrackioMetricsSource`, and `MetricsSource`. Importing
`dualstate_hub` or `dualstate_hub.training` never imports `torch`, `transformers`,
`sklearn`, or other trainer stacks.

Constructor overrides: `DualStateApi(token=..., endpoint=..., oci_endpoint=...,
hub_endpoint=..., account_token=..., home_dir=..., cache_dir=..., offline=...,
transport=..., warning_handler=...)`. `transport` accepts any `httpx.BaseTransport`,
which is how the test suite injects mock servers.