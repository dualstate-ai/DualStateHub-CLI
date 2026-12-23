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
  "metrics": {"loss": 1.23, "mean_token_accuracy": 0.69},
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

## Data surfaces

- `POST /api/repos/create` with `type: "checkpoint"` and optional `run_id`.
- `GET /api/checkpoints` (requires authentication) and
  `GET /api/checkpoints/<ns>/<name>` carrying
  `"checkpoint": {valid, run_id, uploads: [{label, kind, round, step,
  created_at, bytes, file_counts, metrics}], latest_label, next_upload_seq}`.
- `POST /api/training-runs` (create), `GET /api/training-runs` (list with
  `X-Total-Count`), `GET/PATCH/DELETE /api/training-runs/<id>`,
  `POST /<id>/join`, `POST /<id>/leave`, `GET /<id>/members`,
  `DELETE /<id>/members/<username>`, `POST /<id>/repos`,
  `DELETE /<id>/repos/<ns>/<name>`.
- Uploads use the chunked OCI plane (`/v2/checkpoints/<ns>/<name>/...`) or the
  API commit route; downloads resolve to direct presigned object-store redirects.

## SDK

`DualStateApi` adds `create_training_run`, `list_training_runs`,
`iter_training_runs`, `get_training_run`, `update_training_run`,
`archive_training_run`, `delete_training_run`, `join_training_run`,
`leave_training_run`, `training_run_members`, `remove_training_run_member`,
`attach_checkpoint_repo`, `detach_checkpoint_repo`, `create_checkpoint_repo`,
`create_repo(..., run_id=...)`, `list_checkpoints`, `iter_checkpoints`,
`push_checkpoint`, `list_checkpoint_uploads`, and `download_checkpoint`.

`push_checkpoint(run_id, *, local_dir, files=None, repo=None, label=None,
kind="checkpoint", metrics=None, artifacts=None, namespace=None, tag=True)`:

1. reads the run (and its refs);
2. resolves the repo (`namespace/name`, or `<run-tail>-<username>` under the
   caller's namespace), creating and attaching it with `exists_ok`;
3. builds `<label>/manifest.json` (explicit `artifacts` path→kind map, otherwise
   extension defaults; sha256/bytes; metrics) and the root `run.json`;
4. uploads through the chunked OCI `upload_folder` at `revision=<label>` (the
   registry materializes the commit and creates `refs/tags/<label>`);
5. ensures the tag exists and returns `CheckpointUpload`.

Errors: `TrainingRunNotFound` (a `RepositoryNotFoundError`) and
`CheckpointManifestError` (a `ValidationError`, raised for refused labels,
manifests, and 409 conflicts).

## CLI

```text
ds_hub run create|list|show|join|leave|members|remove|attach|detach|archive|delete
ds_hub checkpoint push LOCAL_DIR --run RUN_ID [--repo NS/NAME] [--label LABEL]
                        [--kind KIND] [--file KIND=PATH]... [--metrics FILE|-]
                        [--tags/--no-tags] [--json]
ds_hub checkpoint pull REPO_ID [--revision REV] [--local-dir DIR]
ds_hub checkpoint uploads REPO_ID [--json]
```

`ds_hub search` stays `models|datasets|containers`; checkpoints are unindexed and
the run page / `checkpoint uploads` is the listing.

## Trainer hooks (`dualstate_hub.training`)

The package imports no training library at module load. Install
`dualstate-hub[trainers]` for `transformers`.

- `DualStateCheckpointCallback(api=None, *, run_id=None, repo=None,
  label_prefix="round", every_n_rounds=None, every_n_steps=None,
  upload_on_save=True, artifacts=None, metrics_source=None, namespace=None,
  metadata=None, fail_on_error=False, background=False)` returns a
  `transformers.TrainerCallback` subclass instance.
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
  and `train.log` (log). Secret-like keys in `config.json` are recursively replaced
  with `<REDACTED>`, and `system.jsonl` is emitted only when at least one row
  carries a resource metric. The hub stores these files; rendering graphs from them
  later is a server-side feature outside 0.3.1.
- Failures are logged and collected on `callback.errors` without aborting the
  training loop unless `fail_on_error=True`. `background=True` submits uploads on
  a worker thread; `callback.wait()` joins pending uploads.
- Manual training loops call `push_checkpoint` at each round boundary with a fresh
  label; see `docs/PYTHON_SDK_GUIDE.md` for the recipe.
