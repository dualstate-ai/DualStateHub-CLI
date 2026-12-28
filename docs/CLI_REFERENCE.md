# CLI reference

Complete reference for the `ds_hub` command line tool: every command, every flag, the
`--json` output contract, environment variables, and exit codes.

DualState Hub™ is a trade mark. Hugging Face is a trade mark of Hugging Face, Inc.
`dualstate-hub` is an independent project and is not affiliated with or endorsed by
Hugging Face.

## Conventions

- `REPO_ID` is `namespace/name` (for example, `acme/bert-base`). A bare `name` works
  for repositories in your own namespace.
- `--repo-type` takes `model` (default), `dataset`, or `container`. Container
  repositories are transferred as artifacts and are never executed by `ds_hub`.
- `--revision` takes a branch, a tag, or a 40 hex character commit sha. The default
  revision is `main`.
- Commands that read from the hub support `--json`, which prints the full raw
  machine-readable payload. Human output is a readable summary and is not a stable
  interface; scripts should always use `--json`.
- Destructive commands (`repo delete`, `repo delete-tag`, `repo delete-branch`,
  `repo delete-file`, `cache delete-cache` without `--dry-run`) ask for confirmation
  on an interactive terminal and refuse to run without `--yes` or `-y` otherwise.

## Global options

| Option | Meaning |
| :-- | :-- |
| `--version`, `-V` | Print `dualstate-hub <version>` and exit. Same output as `ds_hub version`. |
| `--help` | Print help and exit. |
| `--install-completion`, `--show-completion` | Shell completion helpers provided by the CLI framework. |

Running `ds_hub` with no arguments prints help.

## `ds_hub auth`

Manage hub token authentication.

### `ds_hub auth login`

Validate a hub token and store it in `~/.dualstatehub/credentials.json` with `0600`
permissions.

| Flag | Meaning |
| :-- | :-- |
| `--token` | Hub token (`dshub_...`) created in the DualState Hub web interface. Prompted for and hidden when omitted. |

### `ds_hub auth logout`

Remove the stored credentials file. Revoking the token itself happens in the web
interface; logout does not revoke.

### `ds_hub auth whoami`

Print the authenticated user and token role.

| Flag | Meaning |
| :-- | :-- |
| `--json` | Full whoami payload. |

## `ds_hub repo`

Manage repositories, files, tags, and branches. Every `repo` subcommand accepts
`--repo-type` (`model`, `dataset`, `container`).

### `ds_hub repo create REPO_ID`

Create a repository.

| Flag | Meaning |
| :-- | :-- |
| `--private` | Create a private repository. |
| `--gated MODE` | Enable gated access on creation: `manual` or `auto` (public `model`, `dataset`, or `space` repos only). |
| `--org ORG` | Organization namespace, when `REPO_ID` does not carry one. |
| `--exists-ok`, `--exist-ok` | Succeed if the repository already exists instead of failing. Matches `api.create_repo(..., exist_ok=True)`. |

### `ds_hub repo delete REPO_ID`

Delete a repository. Asks for confirmation unless `--yes` or `-y` is passed.

### `ds_hub repo info REPO_ID`

Show repository metadata. When a repository is gated, human output also prints
`gated`, `access_requests`, and `access_status`.

| Flag | Meaning |
| :-- | :-- |
| `--revision` | Branch, tag, or commit sha. |
| `--json` | Full metadata payload. |

### `ds_hub repo files REPO_ID`

List files and directories in a repository tree.

| Flag | Meaning |
| :-- | :-- |
| `--revision` | Branch, tag, or commit sha (default `main`). |
| `--path` | Subdirectory path to list. |
| `--recursive` | List all files recursively. |
| `--json` | Full entries. |

Human output is one line per entry: `type`, human-readable size (for example
`18.4 MiB`), then `path`. `--json` keeps exact integer byte counts.

### `ds_hub repo tags REPO_ID`

List branches and tags. Supports `--json`.

### `ds_hub repo tag REPO_ID TAG`

Create a tag on a revision.

| Flag | Meaning |
| :-- | :-- |
| `--revision` | Target revision (default `main`). |
| `--message` | Optional tag message. |

### `ds_hub repo branch REPO_ID BRANCH`

Create a branch.

| Flag | Meaning |
| :-- | :-- |
| `--starting-point` | Revision to branch from (default `main`). |

### `ds_hub repo settings REPO_ID`

Update visibility, gating, and anonymous-download settings. At least one flag is
required; omitted settings are left untouched on the server.

| Flag | Meaning |
| :-- | :-- |
| `--private` / `--no-private` | Set repository visibility. |
| `--allow-anonymous` / `--no-allow-anonymous` | Allow or forbid anonymous downloads. |
| `--gated MODE` | Set gating mode: `off`, `manual`, or `auto`. |
| `--json` | Updated settings payload. |

### `ds_hub repo access`

Manage gated repository access requests (supported for `model`, `dataset`, and
`space` repositories).

| Command | Meaning |
| :-- | :-- |
| `ds_hub repo access request REPO_ID [--repo-type TYPE] [--field KEY=VALUE]... [--accept-terms/--no-accept-terms] [--json]` | Submit an access request for a gated repository. |
| `ds_hub repo access withdraw REPO_ID [--repo-type TYPE] [--json]` | Withdraw your own pending access request. |
| `ds_hub repo access mine [--json]` | List your own gated access requests across all repositories. |
| `ds_hub repo access list REPO_ID [--status pending\|accepted\|rejected] [--repo-type TYPE] [--limit N] [--offset N] [--query TEXT] [--json]` | List access requests for a repository (requires owner or org admin role). |
| `ds_hub repo access accept REPO_ID USER [--repo-type TYPE] [--json]` | Accept a user's access request. |
| `ds_hub repo access reject REPO_ID USER [--reason TEXT] [--repo-type TYPE] [--json]` | Reject a user's access request with an optional reason (up to 200 characters). |
| `ds_hub repo access cancel REPO_ID USER [--repo-type TYPE] [--json]` | Reset a user's accepted or rejected request back to `pending`. |
| `ds_hub repo access grant REPO_ID USER [--repo-type TYPE] [--json]` | Directly grant a user access to a gated repository. |

### `ds_hub repo report REPO_ID`

Report a repository for policy, safety, or compliance review.

| Flag | Meaning |
| :-- | :-- |
| `--category CAT` | Report category (`cbrn`, `copyright`, `illegal_content`, `malware`, `privacy_pii`, `harassment_csam`, `license_violation`, `authority_order`, `other`). |
| `--description TEXT` | Detailed explanation of the issue (at least 10 characters). |
| `--repo-type TYPE` | Repository type (default `model`). |
| `--evidence URL` | Supporting evidence URL (repeatable). |
| `--json` | Full report receipt payload (`reportId`, `status`, `submittedAt`). |

### `ds_hub repo delete-tag REPO_ID TAG`

Delete a tag. Confirmation unless `--yes` or `-y`. Supports `--json`.

### `ds_hub repo delete-branch REPO_ID BRANCH`

Delete a non-default branch. Confirmation unless `--yes` or `-y`. Supports `--json`.

### `ds_hub repo delete-file REPO_ID PATH_IN_REPO`

Delete a file from a revision.

| Flag | Meaning |
| :-- | :-- |
| `--revision` | Target branch or tag (default `main`). |
| `--commit-message` | Commit message annotation. |
| `--yes`, `-y` | Skip confirmation. |
| `--json` | Result payload including the new commit sha. |

## `ds_hub download`

Download a full repository snapshot, or a single file, into the local cache.

```bash
ds_hub download REPO_ID [FILENAME]
```

| Flag | Meaning |
| :-- | :-- |
| `--revision` | Branch, tag, or commit sha (default `main`). |
| `--repo-type` | `model`, `dataset`, or `container`. |
| `--include GLOB` | Only download matching paths (repeatable). |
| `--exclude GLOB` | Skip matching paths (repeatable). |
| `--local-dir PATH` | Write into a plain local directory instead of the hub cache. |
| `--token TOKEN` | Hub token override for this command. |
| `--force-download` | Re-download files even if already cached. |
| `--local-files-only` | Resolve from the local cache only, never from the network. |
| `--max-workers N` | Concurrent transfer workers (default 4). |

`--include` and `--exclude` cannot be combined with a single `FILENAME` argument.
Without `FILENAME`, the whole snapshot downloads concurrently and resumes if
interrupted. The command prints the resulting local path.

## `ds_hub upload`

Upload a local folder or file to a repository.

```bash
ds_hub upload FOLDER_OR_FILE REPO_ID
```

| Flag | Meaning |
| :-- | :-- |
| `--path-in-repo PATH` | Target file path (single file) or subdirectory prefix (folder). |
| `--revision` | Target branch or tag (default `main`). |
| `--repo-type` | `model`, `dataset`, or `container`. |
| `--commit-message MSG` | Commit message annotation. |
| `--include GLOB` | Only upload matching local paths (repeatable). |
| `--exclude GLOB` | Skip matching local paths (repeatable). |
| `--delete-patterns GLOB` | Prune matching remote files before applying local files (repeatable; `'*'` replaces the remote tree under the prefix). |
| `--max-workers N` | Concurrent upload workers (default 4). |
| `--private` | Create the repository as private if it does not exist. |
| `--token TOKEN` | Hub token override for this command. |

Files already present in the target revision under the same content digest are
skipped. The command prints the materialized commit sha.

## `ds_hub search`

Search models, datasets, and containers on DualState Hub.

### `ds_hub search models [QUERY]` / `ds_hub search datasets [QUERY]`

| Flag | Meaning |
| :-- | :-- |
| `--filter tag:value` | Tag filter (repeatable). |
| `--gated` / `--no-gated` | Filter by gated repository status. Cannot be combined with `--semantic`. |
| `--limit N` | Maximum results (default 20). |
| `--semantic` | Rank results by meaning across repository cards and READMEs instead of keywords. Requires a query; cannot be combined with `--filter` or `--gated/--no-gated`. |
| `--json` | Full result payloads. |

### `ds_hub search containers [QUERY]`

Same flags as `search models` minus `--semantic`. Container repositories are listed
as artifacts; `ds_hub` never executes them.

Human output is one line per result: repository id, then `score=` for semantic
results, then `downloads=` and `private=`.

## `ds_hub cache`

Inspect and clean the local hub cache (`~/.dualstatehub/cache` by default).

### `ds_hub cache dir`

Print the resolved hub cache directory.

### `ds_hub cache scan-cache`

Scan the cache and report repositories, revisions, and reclaimable bytes. Supports
`--json`. Human output prints sizes in binary units (for example `2.0 KiB`); `--json`
reports exact integer bytes.

### `ds_hub cache delete-cache`

Delete cache entries.

| Flag | Meaning |
| :-- | :-- |
| `--pattern GLOB` | Glob matching `repo_id` or the cache directory name. Without a pattern, only dangling blobs are removed. |
| `--dry-run` | Preview the files and bytes without deleting. |
| `--yes`, `-y` | Skip confirmation. |
| `--json` | Full result payload with exact integer bytes. |

## `ds_hub orgs`

Manage organizations and membership. These commands need an account plane session
token (`DS_HUB_ACCOUNT_TOKEN`), not a `dshub_` hub token.

| Command | Meaning |
| :-- | :-- |
| `ds_hub orgs list` | List organizations for the authenticated account. Supports `--json`. |
| `ds_hub orgs create SLUG [--name NAME]` | Create an organization. |
| `ds_hub orgs members ORG` | List members of an organization. Supports `--json`. |

## `ds_hub run`

Manage training runs. A run groups a base model, datasets, members, and their
checkpoint repositories. Runs are private to members and the owning namespace; the
hub stores and relates artifacts and does not run training or orchestrate federated
learning.

| Command | Meaning |
| :-- | :-- |
| `ds_hub run frameworks [--json]` | List the static training framework catalogue served by the hub, including nested federated integrations (`flower`, `nvflare`). |
| `ds_hub run create [--title TEXT] [--mode local\|simulation\|federated] [--framework TEXT] [--base-model NS/NAME[@REV]] [--dataset NS/NAME[@REV]]... [--metadata KEY=VALUE]... [--organization ORG] [--json]` | Create a run in your personal or organization namespace. `--framework` accepts a catalogue id (`trl`, `pytorch`, `sklearn`, `custom`, `federated`) or the legacy write alias `flower`; the server catalogue stays authoritative. Dotted metadata keys nest; values parse as JSON when valid. Prints the run id. |
| `ds_hub run list [--scope mine\|joined\|namespace] [--status active\|archived] [--namespace NS] [--limit N] [--json]` | List runs visible to the authenticated account. |
| `ds_hub run show RUN_ID [--json]` | Show run details, members, and attached checkpoint repo summaries. |
| `ds_hub run join RUN_ID` | Join a run as a participant (idempotent). |
| `ds_hub run leave RUN_ID` | Leave a run; your attached repos are detached and stay private in your namespace. The owner cannot leave. |
| `ds_hub run members RUN_ID [--json]` | List members and roles. |
| `ds_hub run remove RUN_ID USERNAME` | Owner/admin: remove a participant and detach their repos from the run. |
| `ds_hub run attach RUN_ID REPO_ID` | Attach one of your checkpoint repos (`namespace/name`) to the run. |
| `ds_hub run detach RUN_ID REPO_ID` | Detach a checkpoint repo from the run without deleting it. |
| `ds_hub run archive RUN_ID` | Archive the run; joins, attachments, and uploads are refused. |
| `ds_hub run delete RUN_ID [--yes]` | Delete the run; attached repos are detached and kept private in their namespaces. |

## `ds_hub checkpoint`

Push, pull, and list training checkpoint uploads. A checkpoint repository is attached
to one training run, defaults to private, and is never indexed in public search.
Uploads go through the API/OCI plane; raw `git push` is refused. Upload individual
files — do not tar checkpoint bundles (archive layers stay OCI-only and cannot satisfy
the per-upload manifest).

### `ds_hub checkpoint push LOCAL_DIR --run RUN_ID`

| Flag | Meaning |
| :-- | :-- |
| `--run RUN_ID` | Training run to attach/push to (required). The caller is auto-joined if needed. |
| `--repo NS/NAME` | Checkpoint repository; created/attached if missing (default: `<run-tail>-<username>` under your namespace). |
| `--label LABEL` | Upload label matching `^[a-z0-9][a-z0-9._-]{0,63}$` (`main` is reserved). Default: next `round-NNNN` for federated/simulation runs, next `upload-NNNNNN` for local runs. Labels are immutable and never reused; an existing label is refused with a 409. |
| `--kind KIND` | Primary artifact kind: `checkpoint`, `config`, `metric`, `log`, or `diagram` (default `checkpoint`). |
| `--file KIND=PATH` | Declare a file under `LOCAL_DIR` with an explicit kind (repeatable). Without `--file`, files under `LOCAL_DIR` are collected with kind inference from their extension. |
| `--metrics FILE\|-` | JSON object (or `-` for stdin) copied into the upload manifest metrics. |
| `--primary-metric METRIC` | Metric key the trainer declares as primary; written as `manifest.primary_metric`. |
| `--metric-meta FILE\|-` | JSON object file (or `-` for stdin when `--metrics` is not also `-`) mapping metric keys to `label`, `role`, `split`, and `direction`; written as `manifest.metric_meta`. |
| `--round N` | Round number recorded in the manifest; needed for site-suffixed labels such as `site1-round-0001` so the hub round timeline still orders by round. |
| `--step N` | Step number recorded in the manifest. |
| `--tags/--no-tags` | Create the label tag after upload (default on; the OCI push normally creates it). |
| `--json` | Emit the upload summary as JSON. |

The command writes a root `run.json` and `<label>/manifest.json` (sha256 and byte
length per file), uploads through the chunked OCI plane at `revision=<label>`, and
prints the label, repository, and file count. Web-active files (`.html`, `.js`,
`.svg`, …) are refused; diagrams are PNG/PDF. The `--round` and `--step` values
are stored in `manifest.json` even when the label does not match `round-NNNN`:

```bash
# Local run: default label upload-000001, then upload-000002, ...
ds_hub checkpoint push ./out --run <run-id> --repo alice/pytorch-run --step 250

# Canonical metric contract: declare the primary metric and metric meta
ds_hub checkpoint push ./epoch-10 --run <run-id> --repo alice/pytorch-run \
  --metrics ./metrics.json --primary-metric val_accuracy --metric-meta ./metric_meta.json

# Federated site: site-suffixed label with an explicit round for manifest.round
ds_hub checkpoint push ./round-1 --run <run-id> --repo alice/site1-flare \
  --label site1-round-0001 --round 1 --step 250 \
  --metrics ./metrics.json --primary-metric val_accuracy

# Flower and NVIDIA FLARE share this interface; native FLARE
# metrics_summary.json / round_metrics.jsonl are parsed by the hub viewer
# when history.csv and summary.json are absent and the files are listed.

# Inspect the catalogue and resolve legacy flower alias:
ds_hub run frameworks --json
ds_hub run create --title "FL" --mode simulation --framework federated \
  --metadata integration=flower
```

### `ds_hub checkpoint pull REPO_ID [--revision REV] [--local-dir DIR]`

Download a checkpoint revision or round label (`--revision round-0001`). Defaults to
`main` and the hub cache.

### `ds_hub checkpoint uploads REPO_ID [--json]`

List the validated uploads recorded for a checkpoint repository (label, kind, bytes,
creation time). Checkpoints are not in `ds_hub search`.

## Training framework recipes

Catalogue ids are `trl`, `pytorch`, `sklearn`, `custom`, and `federated` (nested
`flower` and `nvflare` integrations); `ds_hub run frameworks` prints them. `mode`
is the authoritative topology: `local`, `simulation` (federated simulation), or
`federated`. The legacy `--framework flower` write alias keeps working: the server
stores `framework = "federated"` and sets `metadata.integration = "flower"`. New
`PyTorch`, `scikit-learn`, and custom uploads can use the `CheckpointReporter`
Python helper or the CLI directly; existing labels are immutable and a reused
label is refused with a 409.

### PyTorch

```bash
ds_hub run create --title "ResNet fine-tune" --mode local --framework pytorch
ds_hub checkpoint push ./epoch-1 --run <run-id> --repo alice/resnet-run \
  --step 250 --metrics ./metrics.json
# default label: upload-000001 (local run)
```

Create a fresh `LOCAL_DIR` per save epoch and omit `--label` for the next
`upload-NNNNNN`, or pass `--label epoch-0001`. Each upload writes the metrics
archive (`history.csv`, `summary.json`, redacted `config.json`) when pushed via
the Python reporter; CLI uploads carry whichever files you place in `LOCAL_DIR`.
Canonical metric keys stay stable across frameworks (`train_loss`, `val_loss`,
`train_accuracy`, `val_accuracy`, `val_macro_f1`, `val_r2`): pass `--metrics`
with those keys and declare `--primary-metric val_accuracy` so the hub panel
leads with the run's real objective. `--metric-meta` maps a key to an explicit
`label`, `role`, `split`, or `direction` when the curated vocabulary needs
clarification (for example a custom `val`-split loss key). `.npz`, `.skops`,
`.joblib`, `.pkl`, `.pickle` and `.onnx` files infer the `checkpoint` kind when
`--file` is not given.

### Flower and NVIDIA FLARE

Both federated runtimes use the same `ds_hub checkpoint push` interface and the
same `CheckpointReporter` / `push_checkpoint` arguments (`round`,
`primary_metric`, `metric_meta`); the hub renders every federated upload through
one unified round interface. For NVIDIA FLARE remember the FLARE round is
0-based while hub labels are 1-based, so record the hub round explicitly:

```bash
# Flower participant
ds_hub checkpoint push ./round-1 --run <run-id> --repo alice/flower-site1 \
  --label round-0001 --round 1 --metrics ./metrics.json --primary-metric val_accuracy

# NVIDIA FLARE site: FLARE round 0 mapped to hub label/round 1
ds_hub checkpoint push ./flare-round-0 --run <run-id> --repo alice/flare-site1 \
  --label site1-round-0001 --round 1 --metrics ./metrics.json \
  --primary-metric val_accuracy

# Hub viewer native fallback (no history.csv/summary.json): list the FLARE
# metric files in the upload, for example round_metrics.jsonl and
# metrics_summary.json, and the viewer parses them automatically.
```

### scikit-learn

```bash
ds_hub run create --title "Churn model" --mode local --framework sklearn
ds_hub checkpoint push ./model-out --run <run-id> --repo alice/churn-run \
  --file checkpoint=model.skops --file config=model_config.json \
  --metrics ./metrics.json
```

Prefer `skops`, ONNX, or JSON for portable estimator artifacts. `.joblib`,
`.pkl`, `.pickle`, `.skops`, and `.onnx` map to the `checkpoint` kind. `.skops`
and `.onnx` are not content-scan targets; plain pickle streams and PyTorch `.pt`
state dictionaries are walked by the pickle scanner. A real `joblib.dump` of a
fitted scikit-learn pipeline embeds NumPy array buffers between pickle chunks,
so the walker stops early and the repository settles `unscanned`. There is no
scanner exception for scikit-learn artifacts.

### Custom

```bash
ds_hub run create --title "Custom trainer" --mode local --framework custom \
  --metadata trainer=our-trainer --metadata framework_version=1.4.0
ds_hub checkpoint push ./out --run <run-id> --repo alice/custom-run --step 1000
```

Keep trainer identity in `metadata.trainer` / `metadata.framework_version`;
`framework` stays a catalogue id and is immutable on the run.

### Federated: Flower and NVIDIA FLARE

```bash
ds_hub run create --title "SmolLM2 FL" --mode simulation --framework federated \
  --metadata integration=flower --metadata rounds=20
# One checkpoint repo per participant/site; round labels are 1-based:
ds_hub checkpoint push ./round-0001 --run <run-id> --repo alice/site1-flower \
  --label round-0001 --file checkpoint=model.pt --metrics ./metrics.json
ds_hub checkpoint push ./final --run <run-id> --repo alice/site1-flower \
  --label upload-000001 --step 500
```

NVIDIA FLARE caveats:

- FLARE `input_model.current_round` is 0-based by default while hub labels such as
  `round-0001` are 1-based. Map the label explicitly (`round-{flare_round + 1:04d}`)
  and record `flare_round` in config/metadata so provenance is unambiguous.
- Multiple FLARE sites pushing to the same repo and label collide because labels
  are immutable and overwrite is refused. Use one checkpoint repository per site,
  site-suffixed labels such as `site1-round-0001` with `--round` so
  `manifest.round` still orders the hub timeline, or a single server-side uploader:

```bash
ds_hub checkpoint push ./round-1 --run <run-id> --repo alice/site1-flare \
  --label site1-round-0001 --round 1 --file checkpoint=model.pt \
  --file metric=history.csv --file metric=summary.json
```

- The hub viewer reads `<label>/history.csv` and `summary.json`; when both are
  absent it also parses FLARE's native `metrics_summary.json` and
  `round_metrics.jsonl` if those files are listed in the upload manifest or
  repository tree. Upload hub-compatible files (the Python reporter writes them)
  or list the FLARE files as metric artifacts when you also want them parsed.
- Default FLARE recipes overwrite `FL_global_model.pt` every round and do not keep
  immutable per-round global checkpoints; start with client-local per-round uploads
  or downloaded final artifacts, and use a server-side persistor/event listener to
  snapshot and push the global model per round if needed.
- `nvflare.client.hf.patch(trainer)` can write trainer checkpoints under the output
  directory, but it has no DeepSpeed/FSDP support, no `load_best_model_at_end=True`,
  one patched trainer per process, and `save_total_limit` rotation; upload each
  round before rotation. In Python, use `CheckpointReporter(..., background=True)`
  so hub uploads stay off the training critical path.

For a working server-side uploader reference, see
[`examples/quickstart-ds-hub-nvflare`](../examples/quickstart-ds-hub-nvflare/README.md):
its `HubPTFileModelPersistor` snapshots the aggregated global model each round,
pushes synchronous `round-NNNN` labels, records `flare_round` in the checkpoint
config, and logs per-site `nodes/site-<n>/` curves, so one server job owns the
checkpoint repository instead of per-site pushes.

See [PYTHON_SDK_GUIDE.md](PYTHON_SDK_GUIDE.md) for complete PyTorch, scikit-learn,
custom, Flower, and NVIDIA FLARE code examples.

## `ds_hub verify`

Read supply chain evidence for a repository: scan status and attestation state. This
is evidence to review, not a quality or regulatory guarantee.

```bash
ds_hub verify REPO_ID [--revision REVISION] [--repo-type TYPE] [--json]
```

Human output prints repository, revision and digest when present, the pipeline
status, and the attestation state. `--json` returns the full payload including the
signed attestation envelope.

## `ds_hub env`

Print the resolved configuration and environment: version, platform, whether the
binary is frozen, all three endpoint hosts, home and cache directories, and offline
mode. Supports `--json`.

## `ds_hub version`

Print `dualstate-hub <version>`. Identical output to the root `--version` flag.

## Environment variables

The client reads only its own namespace. It never reads `HF_*` variables.

| Variable | Meaning | Default |
| :-- | :-- | :-- |
| `DS_HUB_TOKEN` | Hub token (`dshub_...`). | None |
| `DS_HUB_ENDPOINT` | Registry control plane host root. | `https://registry.dualstate.eu` |
| `DS_HUB_OCI` | OCI data plane host. | `https://oci.dualstate.eu` |
| `DS_HUB_ACCOUNT_ENDPOINT` | Account plane host. | `https://hub.dualstate.eu` |
| `DS_HUB_ACCOUNT_TOKEN` | Session token for account-admin operations (`orgs`, token minting). | None |
| `DS_HUB_HOME` | Configuration and credentials directory. | `~/.dualstatehub` |
| `DS_CACHE_DIR` | Content-addressed cache directory. | `~/.dualstatehub/cache` |
| `DS_HUB_OFFLINE` | Disable network access (`1`, `true`, `yes`, `on`). | `false` |

## Exit codes

| Code | Meaning |
| :-- | :-- |
| `0` | Success. |
| `1` | Error: a hub, network, or validation failure (with a hint on stderr), or a declined confirmation. |
| `2` | Usage error: malformed flags or arguments. |
| `130` | Interrupted with `KeyboardInterrupt`; in-flight OCI upload sessions are cancelled. |

## Standalone binaries

`ds_hub` is also distributed as self-contained executables attached to each GitHub
release, for machines without a Python installation:

| Asset | Platform |
| :-- | :-- |
| `ds_hub-<version>-arm64` | macOS, Apple Silicon (`arm64`) |
| `ds_hub-<version>-linux-amd64` | Linux, x86_64 |
| `ds_hub-<version>-linux-arm64` | Linux, aarch64 |

Details that matter in practice:

- The macOS artifact carries a Developer ID signature and a notarization ticket, so
  Gatekeeper accepts it on first download.
- The Linux artifacts require glibc 2.35 or newer (Debian 12, Ubuntu 22.04, and
  newer). They are built inside `python:3.13-slim-bookworm`.
- One-file binaries extract into `/tmp` at startup. On hardened hosts with a `noexec`
  or read-only `/tmp`, use the `pip` or `uv` installation instead.
- The binaries ship the same command surface and the same registry behaviour as the
  wheel. They add no commands, and they never execute container repositories.
- Every release also carries a `SHA256SUMS` file; verify a download with
  `sha256sum -c SHA256SUMS`.

Building the binaries from source is documented in [PACKAGING.md](PACKAGING.md).