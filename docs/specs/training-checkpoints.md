# Training runs and checkpoints — client contract (0.3.0)

DualState Hub is complementary to Hugging Face and Flower Labs: it stores and
relates training artifacts and runs. It does not orchestrate training or
federated learning and does not partition datasets.

## Repository type `checkpoint`

- Hub URL prefix `/checkpoints/<namespace>/<name>`; OCI name
  `checkpoints/<namespace>/<name>` (lowercased); artifact type
  `application/vnd.dualstatehub.checkpoint.v1+json`; cache folder
  `checkpoints--<namespace>--<name>`.
- Git-backed with immutable upload directories `<label>/…` and a root `run.json`;
  every upload writes `<label>/manifest.json`. Labels match
  `^[a-z0-9][a-z0-9._-]{0,63}$` (`main` is reserved) and are tagged
  `refs/tags/<label>`.
- Private by default; run members read each other's attached repositories; only
  the owning namespace writes. Raw `git push` is refused — upload through the
  API/OCI plane (`push_checkpoint`, `ds_hub checkpoint push`, the trainer
  callback, `hf upload`, or `oras`).
- Excluded from public search/showcase/catalogue/MCP; no Hugging Face import.
- Web-active files (`.html`, `.js`, `.svg`, …) are refused; diagrams are PNG/PDF.
  Upload individual files, never tar checkpoint bundles (archive layers stay
  OCI-only and cannot satisfy the per-upload manifest).

### `run.json` (root)

```json
{
  "schema_version": 1,
  "run_id": "run_01jf4t9k3m8x2cqa5v7b6n0d2e",
  "namespace": "alice",
  "name": "fl-smollm2-p0",
  "base_model": {"namespace": "dualstate-ai", "name": "smollm2-135m", "revision": "main"},
  "datasets": [{"namespace": "dualstate-ai", "name": "flower-tune", "revision": "main"}],
  "created_at": "2026-12-22T10:00:00Z",
  "updated_at": "2026-12-22T10:42:11Z",
  "tool": "dualstate-hub/0.3.0"
}
```

`namespace`/`name` identify the checkpoint repository. `base_model` and `datasets`
must match the attached run's normalized references (the helper copies them from
the run detail; a run without references yields `null`/`[]`).

### `<label>/manifest.json`

```json
{
  "schema_version": 1,
  "label": "round-0003",
  "round": 3,
  "created_at": "2026-12-22T10:41:55Z",
  "tool": "dualstate-hub/0.3.0",
  "metrics": {"loss": 1.23, "mean_token_accuracy": 0.69, "val_accuracy": 0.91},
  "primary_metric": "val_accuracy",
  "metric_meta": {
    "val_loss": {"label": "Validation loss", "role": "loss", "split": "val", "direction": "lower"},
    "mean_token_accuracy": {"role": "accuracy", "split": "train", "direction": "higher"}
  },
  "files": [
    {"path": "round-0003/adapter_model.safetensors", "kind": "checkpoint",
     "bytes": 17825792, "sha256": "<64 lowercase hex>"}
  ]
}
```

Kinds are `checkpoint`, `config`, `metric`, `log`, and `diagram`. `sha256` is the
bare 64-hex digest; `bytes` is the exact file size. The manifest describes the
payload, not itself. Existing label directories are immutable; a new commit that
reuses a label is refused.

`primary_metric` is an optional string or `null`; when non-null its trimmed value
is non-empty, at most 128 characters, and contains no control characters or
newlines. `metric_meta` is an optional object or `null` mapping a metric key
(non-empty, at most 128 characters) to an object with optional `label`
(non-empty, at most 64 characters), `role` (`loss`, `accuracy`, `f1`,
`precision`, `recall`, `r2`, `perplexity`, `rate`, `count`, `time`, `other`),
`split` (`train`, `val`, `test`, or `null`), and `direction` (`lower`, `higher`,
`neutral`). Unknown nested keys are rejected, and the object is capped at 64
entries and 16 KiB serialized. Both fields stay optional, old manifests remain
valid, the SDK omits them when unset or empty, and `metric_meta` is not passed
through secret-key redaction (so `mean_token_accuracy` keeps its metadata).

## Data surfaces

- `POST /api/repos/create` with `type: "checkpoint"` and optional `run_id`.
- `GET /api/checkpoints` (requires authentication) and
  `GET /api/checkpoints/<ns>/<name>` carrying
  `"checkpoint": {valid, run_id, uploads: [{label, kind, round, step,
  created_at, bytes, file_counts, metrics, primary_metric?, metric_meta?}],
  latest_label, next_upload_seq}` (`primary_metric` and `metric_meta` appear only
  when recorded on the upload manifest).
- `POST /api/training-runs` (create), `GET /api/training-runs` (list with
  `X-Total-Count`), `GET/PATCH/DELETE /api/training-runs/<id>`,
  `POST /<id>/join`, `POST /<id>/leave`, `GET /<id>/members`,
  `DELETE /<id>/members/<username>`, `POST /<id>/repos`,
  `DELETE /<id>/repos/<ns>/<name>`.
- Uploads use the chunked OCI plane (`/v2/checkpoints/<ns>/<name>/...`) or the
  API commit route; downloads resolve to direct presigned object-store redirects.

## Framework catalogue (registry, D25)

- Static registry catalogue ids: `trl`, `pytorch`, `sklearn`, `custom`,
  `federated` (the last carries nested integrations `flower` and `nvflare`).
  Served authenticated at `GET /api/training-runs/frameworks` (SDK
  `api.list_training_frameworks()`, CLI `ds_hub run frameworks [--json]`) and
  publicly at `GET /api/training/frameworks`. The client does not hardcode the
  list; the server catalogue is authoritative.
- `POST /api/training-runs` accepts the legacy `flower` alias, stores
  `framework = "federated"` and sets `metadata.integration = "flower"` when it
  was used. Existing production runs are discarded, so stored payloads are not
  normalized.
- Default kind by suffix includes `.joblib`, `.pkl`, `.pickle`, `.skops`,
  `.npz` and `.onnx` as `checkpoint`.

## SDK

`DualStateApi` adds `list_training_frameworks`, `create_training_run`,
`list_training_runs`, `iter_training_runs`, `get_training_run`,
`update_training_run`, `archive_training_run`, `delete_training_run`,
`join_training_run`, `leave_training_run`, `training_run_members`,
`remove_training_run_member`, `attach_checkpoint_repo`, `detach_checkpoint_repo`,
`create_checkpoint_repo`, `create_repo(..., run_id=...)`, `list_checkpoints`,
`iter_checkpoints`, `push_checkpoint`, `list_checkpoint_uploads`, and
`download_checkpoint`.

`push_checkpoint(run_id, *, local_dir, files=None, repo=None, label=None,
kind="checkpoint", metrics=None, primary_metric=None, metric_meta=None,
artifacts=None, namespace=None, tag=True, round=None, step=None)`:

1. reads the run (and its refs);
2. resolves the repo (`namespace/name`, or `<run-tail>-<username>` under the
   caller's namespace), creating and attaching it with `exists_ok`;
3. when `label` is omitted, picks the next `round-NNNN` only when
   `run.mode in ("federated", "simulation")` and the next `upload-NNNNNN` when the
   run is local; an explicit label must not already exist (409);
4. builds `<label>/manifest.json` (explicit `artifacts` path→kind map, otherwise
   extension defaults; sha256/bytes; metrics; optional `primary_metric` and
   `metric_meta`; explicit `round`/`step` override label-inferred values) and the
   root `run.json`;
5. uploads through the chunked OCI `upload_folder` at `revision=<label>` (the
   registry materializes the commit and creates `refs/tags/<label>`);
6. ensures the tag exists and returns `CheckpointUpload`.

Errors: `TrainingRunNotFound` (a `RepositoryNotFoundError`) and
`CheckpointManifestError` (a `ValidationError`, raised for refused labels,
manifests, and 409 conflicts).

## CLI

```text
ds_hub run frameworks [--json]
ds_hub run create|list|show|join|leave|members|remove|attach|detach|archive|delete
ds_hub checkpoint push LOCAL_DIR --run RUN_ID [--repo NS/NAME] [--label LABEL]
                        [--kind KIND] [--file KIND=PATH]... [--metrics FILE|-]
                        [--primary-metric METRIC] [--metric-meta FILE|-]
                        [--round N] [--step N] [--tags/--no-tags] [--json]
ds_hub checkpoint pull REPO_ID [--revision REV] [--local-dir DIR]
ds_hub checkpoint uploads REPO_ID [--json]
```

`ds_hub run create --framework` accepts a catalogue id (`trl`, `pytorch`,
`sklearn`, `custom`, `federated`) or the legacy alias `flower`; no Typer choices
are hardcoded. `ds_hub checkpoint push --round` / `--step` populate
`manifest.round` / `manifest.step` for labels that do not encode them (for
example `site1-round-0001`). `--primary-metric` writes `manifest.primary_metric`
and `--metric-meta` reads a JSON object file (or stdin when `--metrics` is not
also `-`) into `manifest.metric_meta`.

## Metric contract and canonical keys

The hub adaptive Run metrics panel reads each upload's `history.csv`,
`summary.json`, and `manifest.json` and uses a curated vocabulary for key names
until a trainer declares explicit metadata. Canonical keys stay stable across
frameworks: `train_loss`, `val_loss`, `train_accuracy`, `val_accuracy`,
`val_macro_f1` and `val_r2`. Declare `primary_metric="val_accuracy"` (or another
key) through the reporter or `--primary-metric`; add `metric_meta` only where a
key needs an explicit display label or role (for example labeling `val_log_loss`
as a validation loss).

Federated runtimes share one interface: Flower, NVIDIA FLARE, and custom
federated loops pass the same `round`, `primary_metric` and `metric_meta` through
`CheckpointReporter` or `push_checkpoint`. The hub viewer renders every
federated upload through one round normalizer with no provider-specific
branching. When `history.csv` and `summary.json` are absent, the viewer also
parses NVIDIA FLARE's native `round_metrics.jsonl` (or
`metrics/round_metrics.jsonl`) and `metrics_summary.json` (or
`metrics/metrics_summary.json`) if those files are listed in the upload manifest
or repository tree; it never guesses unlisted paths.

### Per-node history (federated)

Every federated upload may additionally carry one history per participant
inside the same `<label>/` directory:

```text
<label>/
  history.csv                      # aggregate/global curve (unchanged)
  summary.json                     # aggregate/global summary (unchanged)
  config.json
  nodes/<node-id>/history.csv      # one row per local step for that node
  nodes/<node-id>/summary.json     # optional per-node summary
```

- `<node-id>` matches `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$` and must not contain
  `..`; slashes and path traversal are rejected, and case-insensitive duplicate
  node ids within one upload are refused (for example `Client-0` and
  `client-0`). Prefer lowercase ids such as `client-0`, `client-1`.
- `nodes/<node-id>/history.csv` uses the same schema as the root `history.csv`
  (`step,epoch,<numeric scalars>`). Steps restart at 1 in each round, matching
  the per-round archive model.
- Node files are listed in `<label>/manifest.json` `files[]` with kind `metric`;
  no framework-specific manifest field is introduced. Because `.json` defaults
  to kind `config` under suffix inference, callers using raw `push_checkpoint`
  must declare `nodes/<node-id>/summary.json` as `metric` through `artifacts=`.
- Root `history.csv` stays the aggregate curve (for Flower, the mean across
  clients) and `manifest.metrics` stays aggregate-only — never per-node keys,
  remaining within the 32 KiB limit. `system.jsonl` is root-only.
- This layout is provider-neutral: Flower, NVIDIA FLARE, and custom federated
  loops can write it with no Hub branching. FLARE's one-checkpoint-repository-
  per-site layout remains valid; when no node files are present the Hub treats
  repository identity as the participant.

`CheckpointReporter.log_node(node_id, scalars, step=None, epoch=None)` records a
participant curve. Node buffers and step counters are independent of the root
`log(...)` buffer; when `step` is omitted, node steps auto-increment from 1 and
restart at 1 after `begin()`. The reporter does not auto-aggregate node rows
into the root curve (weighting belongs to the caller/strategy), and `begin()`
resets both root and node buffers/counters for the next round.

```python
# Flower participant — same reporter interface as every other example
with CheckpointReporter(
    api,
    run_id=run.id,
    repo="alice/flower-site1",
    mode="simulation",
    framework="federated",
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
    reporter.log({"train_loss": 1.2, "val_log_loss": 0.9, "val_accuracy": 0.8}, step=100, epoch=1)
    reporter.save(files="./round-0001", round=1, step=100)

# NVIDIA FLARE site — 0-based FLARE round, 1-based hub label, same contract
with CheckpointReporter(
    api,
    run_id=run.id,
    repo="alice/flare-site1",
    mode="federated",
    framework="federated",
    label_prefix="round",
    primary_metric="val_accuracy",
) as reporter:
    reporter.log({"train_loss": 0.7, "val_accuracy": 0.87}, step=200, epoch=2)
    reporter.save(files="./round-0002", round=r + 1, step=200)
```

`ds_hub search` stays `models|datasets|containers`; checkpoints are unindexed and
the run page / `checkpoint uploads` is the listing.

## Trainer hooks (`dualstate_hub.training`)

The package imports no training library at module load; importing
`dualstate_hub` or `dualstate_hub.training` never pulls in `torch`,
`transformers`, `sklearn`, or other trainer stacks. Install
`dualstate-hub[trainers]` for `transformers`.

- `CheckpointReporter(api=None, *, run_id=None, repo=None, framework=None,
  mode="local", label_prefix=None, artifacts=None, metrics_source=None,
  namespace=None, metadata=None, config=None, primary_metric=None,
  metric_meta=None, fail_on_error=False, background=False)` is the
  transformer-free reporter for PyTorch, scikit-learn, custom, and federated
  loops.
  - `framework` and `mode` are first-class; `label_prefix` defaults from the mode
    (`round` for `federated`/`simulation`, `upload` for `local`). With the default
    label prefix, `save()` delegates label selection to `push_checkpoint`'s
    mode-aware default; an explicit prefix resolves the next `<prefix>-NNNN` from
    existing uploads.
  - `log(scalars, step=None, epoch=None)` buffers finite numeric scalars keyed by
    step (auto-incrementing when omitted).
  - `log_node(node_id, scalars, step=None, epoch=None)` buffers one participant's
    curve independently (validated node id with no `..`, independent step counter
    starting at 1, shared-step rows merged). `save()` writes `nodes/<node-id>/history.csv` and
    `nodes/<node-id>/summary.json` as kind `metric` alongside the unchanged root
    files; use `artifacts=` to declare them when calling raw `push_checkpoint`.
  - `save(files=None, *, label=None, round=None, step=None, metrics=None,
    config=None, log_text=None, primary_metric=None, metric_meta=None)` stages
    `history.csv`, `summary.json`, redacted `config.json`, optional
    `system.jsonl`/`train.log`, saved files under `saved/`, and declared artifacts
    under `extra/`, then calls `push_checkpoint`. Every save passes
    `primary_metric` and `metric_meta`, with optional per-save overrides.
  - `finish()` joins pending background upload futures; `__enter__`/`__exit__`
    call it on exit. `wait()`/`drain_errors()` mirror the callback helpers.
  - Failures are logged and collected on `reporter.errors` unless
    `fail_on_error=True`.
- `DualStateCheckpointCallback(api=None, *, run_id=None, repo=None,
  framework=None, mode=None, label_prefix=None, every_n_rounds=None,
  every_n_steps=None, upload_on_save=True, artifacts=None, metrics_source=None,
  namespace=None, metadata=None, primary_metric=None, metric_meta=None,
  fail_on_error=False, background=False)` returns
  a `transformers.TrainerCallback` subclass instance that wraps a
  `CheckpointReporter` instead of duplicating merge/label/flush logic. When it
  auto-creates a run it defaults `framework="trl"` (unless `framework` or
  `metadata["framework"]` is given) and resolves `mode` from the argument or
  `metadata["mode"]` (default `local`).
- Hooks: `on_train_begin` captures training args and model config; `on_log`
  buffers finite scalar entries keyed by step/epoch; `on_evaluate`/`on_epoch_end`
  flush at round boundaries; `on_save` records the saved checkpoint directory and
  uploads immediately when `upload_on_save=True` (the default); `on_train_end`
  uploads the final round. Repeated `fit()` starts a new label.
- Provider bridges: `WandbMetricsSource` and `TrackioMetricsSource` read an
  already-configured provider's finalized history/summary; they never register a
  `report_to` backend or patch transformers/trl. Detection uses
  `trainer.args.report_to` plus `sys.modules` only.
- End-of-run metrics archive uploaded with each round: `history.csv` (metric),
  `summary.json` (metric), `config.json` (config), optional `system.jsonl` (log)
  and `train.log` (log), plus optional per-participant
  `nodes/<node-id>/history.csv` and `nodes/<node-id>/summary.json` (both metric)
  when `log_node()` is used. Credential-like keys (including camelCase and plural
  forms such as `hub_token`, `access_tokens`, `wandb_api_key`) and
  credential-shaped values (provider token prefixes, private keys, JWTs, bearer or
  URL query credentials, and high-entropy secret strings) are replaced with
  `<REDACTED>` in `config.json`, history/summary rows, manifest metrics, and
  `train.log`. Model and training parameters that merely mention tokens
  (`image_token_index`, `max_new_tokens`, `tokenizer_class`, ...) and numeric
  token metrics (`mean_token_accuracy`, `token_entropy`, `token_healing`, ...)
  are preserved, and `system.jsonl` is emitted only when at least one row carries
  a resource metric. Files copied from `saved/` (the checkpoint directory) and
  `extra/` (declared artifacts) are uploaded byte for byte; the exceptions are
  credential-named files in `saved/` (`training_args.bin`, `.env`, `.env.*`,
  `.netrc`, `.git-credentials`, `.htpasswd`, `credentials.json`,
  `secrets.json`, `id_rsa*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`), which are
  skipped because `transformers.Trainer` pickles the raw `hub_token` into
  `training_args.bin`, and UTF-8 text files uploaded with kind `log`, which are
  passed through `redact_text` before staging. The hub stores these files;
  rendering graphs from them later is a server-side feature outside 0.3.1.
- Failures are logged and collected on `callback.errors` without aborting the
  training loop unless `fail_on_error=True`. `background=True` submits uploads on
  a worker thread; `callback.wait()` / `reporter.finish()` join pending uploads.

## Framework recipes

- **PyTorch (`pytorch`)**: plain PyTorch, Accelerate, or Lightning loops use
  `CheckpointReporter` (`log` at each step/epoch, `save(files=out_dir, round=...,
  step=...)` at save boundaries) or call `push_checkpoint` directly. Local runs
  default to `upload-NNNNNN` labels.
- **scikit-learn (`sklearn`)**: use `skops`, ONNX, or JSON where practical for
  fitted estimators/config/metrics. `.joblib`, `.pkl`, `.pickle`, `.skops`, and
  `.onnx` default to kind `checkpoint`. `.skops`/`.onnx` are not content-scan
  targets; plain pickle streams and PyTorch `.pt` state dictionaries are walked
  by the scanner. A real `joblib.dump` of a fitted scikit-learn pipeline embeds
  NumPy array buffers between pickle chunks, so the walker stops early and the
  repository settles `unscanned`; compressed joblib is not a safe substitute. No
  scanner exception is added.
- **Custom (`custom`)**: keep `framework` immutable and store free-form trainer
  identity in `metadata.trainer` and `metadata.framework_version`; upload through
  the reporter or `ds_hub checkpoint push`.
- **Federated (`federated`)**: `mode` is authoritative. Runs use `mode="simulation"`
  (federated simulation) or `mode="federated"`. One checkpoint repository per
  participant/site is the simplest collision-free layout; labels are immutable and
  overwrite is refused (409).
  - **Flower**: push each round's checkpoint and metrics with fresh `round-NNNN`
    labels (or omit the label for the next round). Legacy `--framework flower`
    normalizes to `federated` + `metadata.integration="flower"`.
  - **NVIDIA FLARE**: `input_model.current_round` is 0-based while hub labels such
    as `round-0001` are 1-based; map the label explicitly and record
    `flare_round` in config/metadata. Multiple sites pushing to the same repo and
    label collide: use one checkpoint repo per site or site-suffixed labels such
    as `site1-round-0001` with explicit `round=`/`--round` so `manifest.round`
    still orders the hub timeline. The hub viewer reads `<label>/history.csv` and
    `summary.json`; when both are absent it also parses FLARE
    `metrics_summary.json` and `round_metrics.jsonl` if those files are listed in
    the upload manifest or repository tree. Default FLARE recipes overwrite
    `FL_global_model.pt` each round rather than keeping per-round global
    checkpoints; use client-local per-round uploads or a server-side
    persistor/event listener to snapshot the global model, and keep uploads off
    the training critical path (`background=True`). `nvflare.client.hf.patch`
    writes trainer checkpoints with limits (no DeepSpeed/FSDP, no
    `load_best_model_at_end=True`, one patched trainer per process,
    `save_total_limit` rotation), so upload each round before rotation.
    [`examples/quickstart-ds-hub-nvflare`](../../examples/quickstart-ds-hub-nvflare/README.md)
    is the server-side aggregate-upload reference: one `HubPTFileModelPersistor`
    pushes 1-based `round-NNNN` labels with `config.flare_round`, writes
    per-site `nodes/site-<n>/history.csv` and `summary.json` as kind `metric`,
    and stages `model.pt` plus `config.json` each round.

See `docs/PYTHON_SDK_GUIDE.md` and `docs/CLI_REFERENCE.md` for full PyTorch,
scikit-learn, custom, Flower, and NVIDIA FLARE examples.
