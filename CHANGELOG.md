# Changelog

All notable changes to `dualstate-hub` are documented in this file.

## 0.5.1

### Fixes

- Classified `.md` and `.markdown` checkpoint files as `log` instead of
  `checkpoint`, so README and notes files inside a checkpoint folder are no
  longer counted under `file_counts["checkpoint"]`.

## 0.5.0

### Fixes

- Fixed `update_repo_settings()` silently ungating repositories by removing the
  hardcoded `{"gated": False, "xetEnabled": False}` payload. `"gated"` and
  `"gatedConfig"` are now only sent when explicitly passed, `gated=True` is
  rejected with `ValueError`, and empty updates fail fast.
- Mapped `X-Error-Code: GatedRepo` on both HTTP `401` and `403` to
  `GatedRepoError` (preferring `X-Error-Message`), added `DisabledRepoError`
  for `X-Error-Code: DisabledRepo` / `Access to this resource is disabled.`,
  and fixed `extract_error_message()` to extract `disabledReason`/`message`
  from dict `detail` payloads instead of formatting raw Python dicts.
- Fixed single-file LFS downloads in `ds_hub_download()` across multi-hop
  redirects (`302` same-origin `/objects/{oid}` → `307` cross-origin R2
  presigned URL): `Authorization` is now preserved on same-origin hops and
  stripped on cross-origin hops while preserving `Range` resume and `416`
  recovery.

### Gated repositories & content reporting

- Added `DisabledRepoError`, `AccessRequest`, and `AccessRequestUser` to the
  public SDK exports, and extended `RepoInfo` with `gatedConfig`,
  `accessRequests`, `accessRequestCount`, `gatedAccess`, `namespaceClaimed`,
  and `disabled`.
- Added `gated` and `gated_config` parameters to `create_repo()` and
  `update_repo_settings()`, and `gated: bool | None` filtering to
  `list_models()`, `iter_models()`, `list_datasets()`, and `iter_datasets()`.
- Added gated access-request and content-reporting SDK methods on
  `DualStateApi`: `request_access()`, `withdraw_access_request()`,
  `my_access_requests()`, `list_access_requests()`, `accept_access_request()`,
  `reject_access_request()`, `cancel_access_request()`, `grant_access()`, and
  `report_repo()`.
- Added CLI parity: `--gated` on `ds_hub repo create` and
  `ds_hub repo settings`, gated metadata output in `ds_hub repo info`,
  `--gated/--no-gated` on `ds_hub search models` and `datasets`, the
  `ds_hub repo access` command group (`request`, `withdraw`, `mine`, `list`,
  `accept`, `reject`, `cancel`, `grant`), `ds_hub repo report`, and CLI hints
  for `DisabledRepoError` and `GatedRepoError`.

### Examples

- Updated the Flower (`quickstart-ds-hub`, `flowertune-llm-ds-hub`) and NVIDIA
  FLARE (`quickstart-ds-hub-nvflare`) example apps to require
  `dualstate-hub>=0.5.0`.

## 0.4.5

### Examples

- Added `quickstart-ds-hub-nvflare`, an NVIDIA FLARE 2.9.2 simulation example
  that loads model and dataset snapshots through the DualState Hub SDK, trains
  a BERT-tiny sequence classifier across simulated sites, and optionally
  creates a federated `simulation` run through a server-side persistor that
  pushes immutable per-round global checkpoints, aggregate and per-site node
  curves, and `flare_round` provenance to DualState Hub.

### Documentation

- Documented the NVIDIA FLARE quickstart example in the examples catalogue,
  Python SDK guide, CLI reference, and training checkpoint spec as the
  server-side aggregate-upload reference.

## 0.4.4

### Federated metrics

- Added per-node/per-client history curves. `CheckpointReporter.log_node()`
  records participant scalars with independent per-node buffers and step
  counters, `validate_node_id()` enforces safe ids and rejects case-insensitive
  collisions, and `save()` emits `nodes/<node-id>/history.csv` and
  `nodes/<node-id>/summary.json` declared as kind `metric` while root
  `history.csv`, `summary.json`, `manifest.metrics`, and `system.jsonl` remain
  aggregate/root-only.
- Updated `quickstart-ds-hub` and `flowertune-llm-ds-hub` to send stable
  `client-id` values on train and evaluate replies and preserve per-client
  train/eval curves across unequal step counts, partial train/eval
  participation, invalid ids, and missing step payloads.
- Documented the provider-neutral per-node history layout for Flower, NVIDIA
  FLARE, and custom federated loops, including the explicit `metric` kind
  requirement for raw `push_checkpoint` callers.

## 0.4.3

### Examples

- Added `quickstart-ds-hub` and `flowertune-llm-ds-hub`, Flower Message API apps
  that load model, tokenizer, and dataset snapshots through the DualState Hub
  SDK. Both support `push-to-hub` reporting through `CheckpointReporter` for a
  federated simulation run with per-round metrics and immutable `round-NNNN`
  checkpoints; Flowertune also publishes the final LoRA adapter.
- Added frozen-split client-partitioned evaluation, CPU/CUDA/ROCm dependency
  extras, and CPU/server loading safeguards for pre-Ampere GPUs.

### License

- Returned the project to the Apache License, Version 2.0.

## 0.4.2

### Training SDK

- Added optional `primary_metric` and `metric_meta` fields to
  `UploadManifest`, `CheckpointUpload`, `build_upload_manifest`,
  `stage_checkpoint_upload`, `push_checkpoint`, `CheckpointReporter`, and
  `DualStateCheckpointCallback`. Unset or empty values are omitted from the
  serialized manifest, old manifests remain valid, and `metric_meta` bypasses
  secret-key redaction.
- `.npz` files now infer the `checkpoint` kind.

### CLI

- Added `--primary-metric` and `--metric-meta` to `ds_hub checkpoint push`.

### Examples

- Replaced the catalogue with canonical examples: full-MNIST `pytorch-mnist`
  (10 epochs, 3 uploads, `val_accuracy=0.9783`), `sklearn-digits` on a
  committed frozen split (20 epochs, 4 uploads, `val_accuracy=0.9750`), and the
  NumPy `custom-mnist-mlp` (10 epochs, 4 uploads, `val_accuracy=0.9825`).
- Added pinned NumPy to the `custom` dependency group in
  `examples/pyproject.toml` and `examples/uv.lock`.

### Documentation

- Documented the manifest metric contract and canonical metric keys.
- Documented the shared Flower and NVIDIA FLARE reporter/CLI interface and the
  native FLARE metric-file fallback.

## 0.4.1

### Training SDK

- `list_training_frameworks` unwraps the server `{"frameworks": [...]}` envelope
  and rejects malformed catalogue payloads with a validation error.
- `push_checkpoint` and `CheckpointReporter` merge the live repository tree when
  selecting the next upload label, so consecutive uploads do not reuse an
  immutable label while the asynchronous checkpoint summary is stale.

### Examples

- Added a reproducible trainer catalogue under `examples/`: PyTorch MNIST,
  scikit-learn Iris, and a pure-Python custom linear regression example. Each
  example supports `--dry-run`, records deterministic metrics, and pushes
  checkpoints through `CheckpointReporter`.
- Pinned example dependencies in `examples/pyproject.toml` and
  `examples/uv.lock`.
- Documented the catalogue in `README.md`, `docs/GETTING_STARTED.md`,
  `docs/PYTHON_SDK_GUIDE.md`, `docs/CLI_REFERENCE.md`, and
  `docs/specs/training-checkpoints.md`.

## 0.4.0

### Training SDK

- Added the transformer-free `CheckpointReporter` for plain PyTorch,
  scikit-learn, custom trainers and federated loops. It records scalar metrics,
  stages the metrics archive, copies saved files and declared artifacts, and
  pushes checkpoints; `background=True` uploads on a worker thread and joins on
  context-manager exit.
- `DualStateCheckpointCallback` now wraps `CheckpointReporter`. Default upload
  labels follow the run mode (`round-NNNN` for federated/simulation,
  `upload-NNNNNN` for local), and an auto-created run defaults to
  `framework="trl"` unless supplied.
- Added `round` and `step` manifest fields to checkpoint uploads, mode-aware next
  label selection in `push_checkpoint`, `list_training_frameworks` on the SDK,
  `ds_hub run frameworks`, and `--round` / `--step` on checkpoint push.
- Added Python SDK recipes for PyTorch, scikit-learn, custom and federated
  (Flower / NVIDIA FLARE) pipelines.

### Security

- Credential redaction covers training configuration, metrics archives, logs,
  manifest metrics and auto-created run records. Credential-like keys (camelCase,
  plural, concatenated, OIDC `id_token`, `end_user_token`, cookies, DB URLs, ...)
  and credential-shaped values (provider tokens, AWS/Azure/base64 secrets,
  PEM/PGP, JWT/JWE, auth headers, URL query and userinfo credentials,
  high-entropy strings) are replaced with `<REDACTED>`.
- Official model and training token parameters (`image_token_index`,
  `max_new_tokens`, Qwen Omni `*_token_id`, ...) and numeric token metrics
  (`mean_token_accuracy`, `token_entropy`, `token_healing`, ...) are preserved.
- `saved/` checkpoint copies skip credential-named files, including
  `training_args.bin` (which `transformers.Trainer` pickles with the raw
  `hub_token`) and `.env*`, `*.pem`, `*.key`, `credentials.json`, `secrets.json`;
  UTF-8 text files uploaded with kind `log` are scrubbed before staging.
- `CheckpointReporter._ensure_run` redacts metadata and title before calling
  `create_training_run`.

### Documentation

- Documented the archive redaction boundary in `docs/PYTHON_SDK_GUIDE.md` and
  `docs/specs/training-checkpoints.md`.

## 0.3.1

### Fixes

- Redacted secret-like keys recursively in the trainer metrics archive
  `config.json` (for example `training_args.hub_token`, API keys, passwords, and
  nested credentials) before upload.
- `system.jsonl` is now written only when at least one row carries a resource
  metric (GPU/CPU/memory/VRAM/temperature/power/utilisation); step/epoch-only rows
  no longer produce an empty-resource file.
- `upload_on_save=True` (the default) now uploads a round from `on_save`;
  `upload_on_save=False` keeps uploads at `on_train_end` and `every_n_*` boundaries.
- Documented a manual training-loop recipe using `push_checkpoint` in the Python
  SDK guide and checkpoint client contract.

## 0.3.0

### Training runs and checkpoints

- Added the `checkpoint` repository type: hub prefix `/checkpoints/`, OCI name
  `checkpoints/<namespace>/<name>`, artifact type
  `application/vnd.dualstatehub.checkpoint.v1+json`, and cache folder
  `checkpoints--namespace--name`. Checkpoint repos are git-backed, private by
  default, attached to a training run, and excluded from public search/showcase.
- Added SDK training-run methods on `DualStateApi`: `create_training_run`,
  `list_training_runs`, `iter_training_runs`, `get_training_run`,
  `update_training_run`, `archive_training_run`, `delete_training_run`,
  `join_training_run`, `leave_training_run`, `training_run_members`,
  `remove_training_run_member`, `attach_checkpoint_repo`, `detach_checkpoint_repo`,
  `create_checkpoint_repo`, and `create_repo(..., run_id=...)`.
- Added `push_checkpoint`, `list_checkpoint_uploads`, `download_checkpoint`, and
  `list_checkpoints` / `iter_checkpoints`. `push_checkpoint` writes the root
  `run.json` and `<label>/manifest.json` (sha256 and bytes per file), attaches the
  repo, uploads through the chunked OCI plane at `revision=<label>`, and ensures
  the label tag. Labels default to the next `round-NNNN`; existing labels are
  immutable and never reused.
- Added typed models (`TrainingRun`, `TrainingRunMember`, `TrainingRunRepo`,
  `RepoRef`, `TrainingRunCreate`, `TrainingRunUpdate`, `CheckpointUpload`,
  `CheckpointFile`, `RunManifest`, `UploadManifest`) and errors
  `TrainingRunNotFound` and `CheckpointManifestError`.
- Added `ds_hub run` (`create`, `list`, `show`, `join`, `leave`, `members`,
  `remove`, `attach`, `detach`, `archive`, `delete`) and `ds_hub checkpoint`
  (`push`, `pull`, `uploads`). Every `--repo-type` option now accepts `checkpoint`;
  `ds_hub search` stays models/datasets/containers because checkpoints are not
  indexed.

### Trainer hooks (optional extra `[trainers]`)

- Added `dualstate_hub.training.DualStateCheckpointCallback`, a
  `transformers.TrainerCallback` created through a lazy factory (importing the
  package never imports transformers). It captures `on_log` scalars, records the
  `on_save` checkpoint directory, and uploads at round boundaries or train end.
  Upload failures are collected on `callback.errors` without aborting training
  unless `fail_on_error=True`; `background=True` uploads on a worker thread.
- Added provider bridges `WandbMetricsSource` and `TrackioMetricsSource` that read
  an already-configured provider's finalized history/summary without registering a
  `report_to` backend or patching trainer internals.
- Each round uploads an end-of-run metrics archive: `history.csv` (one row per
  logged step), `summary.json` (last/min/max/final values, runtime, total steps),
  `config.json` (merged training args, model config, version pins, datasets), and
  optional `system.jsonl` / `train.log`.
- Optional dependency: `pip install "dualstate-hub[trainers]"` adds
  `transformers`; the base package has no new required dependencies.

### Documentation

- Added `docs/specs/training-checkpoints.md` documenting the checkpoint repository
  contract, manifests, SDK/CLI surface, and trainer hooks.
- Updated README, concepts, CLI reference, SDK guide, getting started, and the
  Hugging Face migration guide with training runs and checkpoints. The hub stores
  and relates training artifacts; it does not run training or orchestrate
  federated learning.

### License

- Documented the 0.2.1 relicensing rationale in README and GOVERNANCE. The project
  moved from Apache-2.0 to MITNC-1.0 because Anthropic restricts AI/ML pretraining
  and research use, and the maintainer intends to return to Apache-2.0 when those
  restrictions are lifted.

## 0.2.1

### License

- Relicensed from Apache-2.0 to the MIT + NO CLAUDE License (MITNC-1.0,
  <https://github.com/the-shop/mitnc>), a source-available license and not
  OSI-approved open source. Anthropic, PBC and its affiliates are excluded
  parties, and all rights are reserved against them.
- Copyright holder: 2026 Massimo Roberto Scamarcia.
- Package metadata updated: `License-Expression: LicenseRef-MITNC-1.0`,
  `LICENSE` included in the wheel and sdist, and the Apache OSI classifier
  removed.
- Standalone `ds_hub` binaries embed the license text, and `LICENSE` is attached
  to GitHub release assets.
- No functional API or CLI behavior changes in this release.
- The project moved from Apache-2.0 to MITNC-1.0 in release 0.2.1 because
  Anthropic restricts AI/ML pretraining and research use. MITNC-1.0 excludes
  Anthropic, PBC and its affiliates and reserves all rights against them. The
  maintainer intends to return the project to Apache-2.0 if and when those
  restrictions are lifted.

## 0.2.0

### CLI (`ds_hub`)

- Added a root `--version` / `-V` option, in addition to `ds_hub version`.
- Fixed `ds_hub verify`: `--json` now emits the full raw payload, and the default
  output prints a readable summary (repository, revision, digest, scan status,
  attestation state, and the server disclaimer when present) instead of duplicating
  the JSON.
- Added `--exist-ok` as an alias of `--exists-ok` on `ds_hub repo create`, matching
  `api.create_repo(..., exist_ok=True)`.
- Human-readable byte sizes (for example `18.4 MiB`) in the default output of
  `ds_hub cache scan-cache`, `ds_hub cache delete-cache`, and `ds_hub repo files`;
  `--json` keeps exact integer bytes.
- Added `ds_hub search containers` and a `--semantic` option on `ds_hub search
  models` and `ds_hub search datasets`, wired to `api.list_containers()` and
  `api.semantic_search()`.
- Expanded the actionable error hints to cover `AnonymousDownloadError`,
  `RepositoryNotFoundError`, `GatedRepoError`, and `RateLimitError` (showing the
  server's `retry_after` when present).
- Plain-English pass over the command and option help strings.

### Documentation

- Rewrote `README.md` for humans: plain-English opening, every technical concept
  explained and linked on first mention, standalone binary installation notes, and a
  progressive quickstart.
- Added the user documentation suite: `docs/GETTING_STARTED.md`,
  `docs/CONCEPTS.md`, `docs/PYTHON_SDK_GUIDE.md`, `docs/CLI_REFERENCE.md`, and
  `docs/MIGRATING_FROM_HUGGINGFACE_HUB.md`.
- Replaced the internal binary runbooks with a sanitized contributor packaging
  guide, `docs/PACKAGING.md`.
- Added `SECURITY.md` (disclosure policy, credential storage, digest verification,
  TLS posture) and `GOVERNANCE.md` (Apache-2.0, DCO 1.1, no CLA, zero telemetry).
- Removed internal sprint artifacts (implementation and readiness specs, session
  prompts) from the public tree and stripped internal tracker comments from
  `.carverci.yml`.

### Packaging

- The source distribution now includes `SECURITY.md` and `GOVERNANCE.md` and stays
  limited to package sources and public metadata.

## 0.1.1

- Restricted PyPI source distribution (`sdist`) contents to package sources and public metadata only.
- Removed internal specification links from `README.md` ahead of PyPI publication.

## 0.1.0

Initial public release of `dualstate-hub` (`dualstate_hub` Python library and `ds_hub` CLI).

### Library (`dualstate_hub`)

- Added `DualStateApi` covering authentication (`whoami`), repository management (`create_repo`, `delete_repo`, `repo_info`, `repo_metadata`, `update_repo_settings`, `update_repo_card`, `repo_readme`), listing and search (`list_models`, `iter_models`, `list_datasets`, `iter_datasets`, `list_containers`, `iter_containers`, `list_tags`, `search`, `semantic_search`), files and revisions (`list_repo_tree`, `list_repo_files`, `get_paths_info`, `list_repo_refs`, `create_tag`, `delete_tag`, `create_branch`, `delete_branch`), organizations and account-admin helpers (`list_orgs`, `create_org`, `org_members`, `list_hub_tokens`, `create_hub_token`, `revoke_hub_token`), and read-only attestation verification (`verify_attestation`).
- Added native Python OCI distribution transfers (`upload_file`, `upload_folder` with `path_in_repo` and `delete_patterns`, `delete_file`, `snapshot_download`) and single-file resolve downloads (`ds_hub_download`), plus top-level convenience helpers (`login`, `logout`, `ds_hub_download`, `snapshot_download`).
- Added content-addressed local cache management (`scan_cache`, `delete_cache`) under `$DS_CACHE_DIR/hub` with per-path file locking (`filelock`), atomic ref updates, unified sha256 blob keying, and per-call `local_files_only` support.
- Added HTTP transport resilience: separate connect/read/write/pool timeouts, exponential backoff with jitter for transient `429`/`5xx` responses and transport errors (including `WriteTimeout`), RFC 9110 HTTP-date and delay-seconds `Retry-After` parsing, HTTP Range download resumption, OCI chunked upload `416` offset recovery, OCI bearer token caching and `401` refresh, concurrent multi-file transfers (`max_workers`), and single-attempt OCI upload session cancellation on interrupt.
- Added typed exception hierarchy (`DualStateHubError`, `AuthError`, `RepositoryNotFoundError`, `EntryNotFoundError`, `GatedRepoError`, `AnonymousDownloadError`, `QuotaExceededError`, `RateLimitError`, `ConflictError`, `ValidationError`, `UnsupportedFeatureError`, `OfflineError`) and configurable subscription warning handling.
- Added PEP 561 `py.typed` marker and dynamic version resolution via `importlib.metadata`.

### CLI (`ds_hub`)

- Added `ds_hub auth` (`login`, `logout`, `whoami`), `ds_hub repo` (`create`, `delete`, `info`, `files`, `tags`, `tag`, `delete-tag`, `branch`, `delete-branch`, `delete-file`, `settings`), `ds_hub download` (snapshot and single-file modes), `ds_hub upload` (folder and single-file modes with `--path-in-repo` and `--delete-patterns`), `ds_hub search` (`models`, `datasets`), `ds_hub cache` (`dir`, `scan-cache`, `delete-cache --dry-run`), `ds_hub orgs` (`list`, `create`, `members`), `ds_hub verify`, `ds_hub env`, and `ds_hub version`.
- Added interactive confirmation prompts (`--yes`/`-y`) on destructive commands, clean stderr subscription notices, actionable error hints for authentication, quota, and offline errors, and exit code `130` on `KeyboardInterrupt`.

### Distribution

- Added a self-contained macOS `arm64` build of `ds_hub` (`packaging/macos/`), so the CLI runs without a Python installation. The built artifact is attached to GitHub releases.
- Added self-contained Linux builds of `ds_hub` for `amd64` and `arm64` (`packaging/linux/`), built inside `python:3.13-slim-bookworm` so they require glibc 2.35 or newer. Both are attached to GitHub releases next to the macOS asset, together with a `SHA256SUMS` file. The smoke gate (`packaging/smoke.sh`) is shared by both platforms.
