# Migrating from Hugging Face Hub

A side-by-side mapping for users coming from `huggingface_hub` and the `hf` CLI, and
for teams that want unmodified `transformers` or `datasets` to run against DualState
Hub.

DualState Hub™ is a trade mark. Hugging Face is a trade mark of Hugging Face, Inc.
`dualstate-hub` is an independent project and is not affiliated with or endorsed by
Hugging Face.

## What stays the same

- **Repository model.** Repositories are `namespace/name`, with branches, tags, and
  commit revisions. The default branch is `main`.
- **API shapes.** The registry speaks the same request and response shapes as the
  [Hugging Face Hub API](https://huggingface.co/docs/hub/api): listing, file trees,
  refs, search, and metadata all use familiar fields (`id`, `sha`, `siblings`,
  `private`, `downloads`, `likes`, `tags`, and so on).
- **Cache layout.** The local cache under `~/.dualstatehub/cache` follows the
  `huggingface_hub` directory convention (`models--namespace--name/snapshots/...`,
  `refs/...`, `blobs/...`), so files cached by `ds_hub` load in `huggingface_hub`
  based tooling.
- **Method names.** Most `HfApi` methods keep their names: `create_repo`,
  `delete_repo`, `repo_info`, `list_models`, `upload_file`, `upload_folder`,
  `delete_file`, `list_repo_refs`, `create_tag`, and others.

## What is different

- **File bytes move over OCI, not git-LFS.** Uploads and downloads use the OCI
  Distribution Spec: chunked, resumable, SHA-256 verified. There is no git-LFS batch
  protocol and no `git` dependency.
- **Repository types.** `model`, `dataset`, `container`, and `checkpoint`. There is
  no Spaces concept. Container repositories are transferred as artifacts and never
  executed. Checkpoint repositories hold training run artifacts in immutable label
  directories (`round-0001/`, …) with a root `run.json` and per-upload manifest; they
  are attached to a training run and uploaded through the API/OCI plane (raw
  `git push` is refused).
- **Training runs.** A lightweight `run_...` record groups the base model, datasets,
  members, and checkpoint repositories. This has no Hugging Face Hub equivalent; the
  hub stores and relates the artifacts and does not run training or orchestrate
  federated learning.
- **No xet.** The client never enables or requires xet storage.
- **Token family.** The primary credential is a `dshub_` hub token minted in the
  DualState Hub web interface. Legacy `hf_` tokens are accepted but never minted.
- **No `HF_*` fallback.** The client reads only `DS_HUB_*` and `DS_*` variables. A
  Hugging Face login on the same machine is never mixed into DualState Hub requests.
- **Typed exceptions.** Errors map onto `DualStateHubError` subclasses
  (`AuthError`, `RepositoryNotFoundError`, `QuotaExceededError`, `RateLimitError`,
  `OfflineError`, and others) instead of a single HTTP error class.

## Python API mapping

| `huggingface_hub` | `dualstate_hub` | Notes |
| :-- | :-- | :-- |
| `HfApi()` | `DualStateApi()` | Same context-manager behavior; add `endpoint=`, `oci_endpoint=` for non-default hosts. |
| `api.whoami()` | `api.whoami()` | Same. |
| `login()` / `logout()` | `login()` / `logout()` | Same; stores `~/.dualstatehub/credentials.json` (`0600`). |
| `hf_hub_download(repo_id, filename)` | `ds_hub_download(repo_id, filename)` | Renamed to avoid clashing with the Hugging Face name. Same arguments and cache behavior. |
| `snapshot_download(repo_id)` | `snapshot_download(repo_id)` | Same name. Transfers over OCI with `max_workers`, resumable. |
| `api.create_repo(...)` | `api.create_repo(...)` | Same arguments, including `exist_ok`. |
| `api.delete_repo(...)` | `api.delete_repo(...)` | Same. |
| `api.repo_info(...)` | `api.repo_info(...)` | Same. |
| `api.update_repo_settings(...)` | `api.update_repo_settings(...)` | Same. |
| `api.list_models(...)`, `api.list_datasets(...)` | Same names | Add `api.list_containers(...)` for the container type. |
| `api.upload_file(...)`, `api.upload_folder(...)`, `api.delete_file(...)` | Same names | `upload_folder` adds `delete_patterns` and concurrent `max_workers`. |
| `api.list_repo_refs(...)`, `create_tag`, `delete_tag`, `create_branch`, `delete_branch` | Same names | Same. |
| `api.list_models(search=...)` | `api.search(...)`, `api.semantic_search(...)` | Semantic search ranks by meaning across cards and READMEs; rows carry a `score`. |
| Organization helpers on `HfApi` | `api.list_orgs()`, `api.create_org()`, `api.org_members()` | Organization admin needs `DS_HUB_ACCOUNT_TOKEN`. |
| `HfHubHTTPError` | `DualStateHubError` hierarchy | Typed subclasses per failure mode; `status_code` and the raw `httpx` response are attached. |
| `scan_cache` / `delete_cache` utilities | `dualstate_hub.scan_cache()`, `dualstate_hub.delete_cache()` | Same concepts, hub cache path. |

Side-by-side, the two most common calls:

```python
# huggingface_hub
from huggingface_hub import hf_hub_download, snapshot_download

path = hf_hub_download("gpt2", "config.json")
snap = snapshot_download("gpt2")
```

```python
# dualstate_hub
from dualstate_hub import ds_hub_download, snapshot_download

path = ds_hub_download("namespace/model-name", "config.json")
snap = snapshot_download("namespace/model-name")
```

## CLI mapping

The Hugging Face command line tool is the `hf` CLI. Its DualState Hub counterpart is
`ds_hub`.

| `hf` CLI | `ds_hub` CLI |
| :-- | :-- |
| `hf auth login` | `ds_hub auth login --token dshub_...` |
| `hf auth whoami` | `ds_hub auth whoami` |
| `hf auth logout` | `ds_hub auth logout` |
| `hf download <repo> [files...]` | `ds_hub download <repo> [filename]` |
| `hf upload <repo> <local> [path-in-repo]` | `ds_hub upload <local> <repo> --path-in-repo <path>` |
| `hf repos` style listing | `ds_hub search models|datasets|containers` |
| (no direct equivalent) | `ds_hub verify <repo>` reads supply chain evidence |
| (no direct equivalent) | `ds_hub cache scan-cache`, `ds_hub cache delete-cache` |

## Environment variable mapping

| `huggingface_hub` variable | `dualstate_hub` variable | Notes |
| :-- | :-- | :-- |
| `HF_TOKEN` | `DS_HUB_TOKEN` | The client never reads `HF_TOKEN`. |
| `HF_ENDPOINT` | `DS_HUB_ENDPOINT` | Defaults to `https://registry.dualstate.eu`. |
| `HF_HOME` | `DS_HUB_HOME` | Defaults to `~/.dualstatehub`. |
| `HF_HUB_CACHE` | `DS_CACHE_DIR` | The hub cache lives under `$DS_CACHE_DIR/hub`. |
| `HF_HUB_OFFLINE` | `DS_HUB_OFFLINE` | Same truthy values (`1`, `true`, `yes`, `on`). |

The `HF_*` names above matter only for `huggingface_hub` itself and for libraries
that read them, such as `transformers` and `datasets` (next section). `ds_hub` and
`dualstate_hub` ignore them entirely.

## Pointing transformers and datasets at DualState Hub

`transformers` and `datasets` resolve models and datasets through their endpoint
variable. Point it at the registry host root and they run against DualState Hub
without any code change:

```bash
export HF_ENDPOINT="https://registry.dualstate.eu"

python - <<'PY'
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained("namespace/model-name")
tokenizer = AutoTokenizer.from_pretrained("namespace/model-name")
PY
```

For a private repository, export your `dshub_` hub token as `HF_TOKEN` for that
process only:

```bash
HF_ENDPOINT="https://registry.dualstate.eu" HF_TOKEN="dshub_your_token" python train.py
```

The same endpoint works for `datasets`:

```bash
HF_ENDPOINT="https://registry.dualstate.eu" python -c \
  "from datasets import load_dataset; ds = load_dataset('namespace/dataset-name')"
```

Use the host root `https://registry.dualstate.eu`, never a path-mounted URL such as
`https://hub.dualstate.eu/registry`: path-mounted endpoints break the URL parsing
that `huggingface_hub` based libraries rely on.

### Apple Silicon: mlx-lm

`mlx-lm` resolves models through `huggingface_hub`, so the same `HF_ENDPOINT`
variable applies:

```bash
HF_ENDPOINT="https://registry.dualstate.eu" \
  mlx_lm.generate --model namespace/model-name --prompt "Hello"
```

Or skip the network entirely by loading a local snapshot that `ds_hub` already
cached:

```bash
snapshot=$(ds_hub download namespace/model-name)
mlx_lm.generate --model "$snapshot" --prompt "Hello"
```

### dualstate-fl

The `dualstate-fl` federated learning framework resolves base model repositories
from DualState Hub by default (with `DS_HUB_TOKEN` for private repositories) through
this same client. See the
[`dualstate-fl` documentation](https://github.com/dualstate-ai/DualStateHub-FL) for
its setup.

## Cache coexistence

Because the cache layout is the `huggingface_hub` one, a model cached by `ds_hub`
can be loaded by `transformers` when the endpoint points at DualState Hub, and vice
versa. If you also use the real Hugging Face Hub on the same machine, point each
tool at the cache it should use (`HF_HUB_CACHE` for Hugging Face tooling,
`DS_CACHE_DIR` for DualState Hub tooling) or accept the shared deduplicated blobs;
digest collisions between the two hubs are not a concern, since identical bytes
produce identical digests.