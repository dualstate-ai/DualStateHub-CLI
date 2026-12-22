# Follow-up spec: HF import with quant, mmproj and MTP selection (0.2.2)

**Status:** planned follow-up for `dualstate-hub` **0.2.2**. Not implemented in 0.2.0.
**Depends on:** DualState Hub server support (`GET /api/imports/preview` and
`selected_files` on `POST /api/imports`), implemented in `DualStateHub` on 2026-12-18.

## Why this exists

The hub now lets a user choose which GGUF quantizations, vision projectors
(`mmproj`) and MTP heads to mirror from a Hugging Face repository, instead of
mirroring every quant in repositories such as
`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`. The web import modal ships that
selector. The CLI and Python SDK in 0.2.0 have no Hugging Face import surface yet,
so 0.2.2 adds the import commands and the same selection contract to both, with no
default that mirrors every quantization.

## Server contract to consume

Base URL is the hub account plane (`DS_HUB_ACCOUNT_ENDPOINT`, default
`https://hub.dualstate.eu`), because these endpoints live on the monolith plane.

### `GET /api/imports/preview`

Query parameters:

| Parameter | Values |
| :--- | :--- |
| `repo_type` | `model` (default) or `dataset` |
| `source_handle` | Hugging Face `org/repo` |

Response (camelCase, as served):

```json
{
  "sourceHandle": "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
  "repoType": "model",
  "sha": "…",
  "totalFiles": 12,
  "totalBytes": 1000,
  "maxRepoBytes": 2199023255552,
  "quants": [
    {
      "key": "UD-Q4_K_XL/model-UD-Q4_K_XL-00001-of-00002.gguf",
      "label": "UD-Q4_K_XL",
      "quant": "ud-q4_k_xl",
      "path": "UD-Q4_K_XL/model-UD-Q4_K_XL-00001-of-00002.gguf",
      "size": 1500,
      "parts": 2,
      "files": [
        {"path": "UD-Q4_K_XL/model-UD-Q4_K_XL-00001-of-00002.gguf", "size": 1000},
        {"path": "UD-Q4_K_XL/model-UD-Q4_K_XL-00002-of-00002.gguf", "size": 500}
      ]
    }
  ],
  "mmproj": [],
  "mtp": [],
  "support": {"fileCount": 1, "bytes": 12},
  "skippedFiles": []
}
```

`quants`, `mmproj` and `mtp` entries share the same option shape. A split GGUF
quant is one option carrying every shard in `files`; the client must send all
shard paths when the option is selected. Non-GGUF repositories return empty
selector lists and import whole-source as before.

### `POST /api/imports`

Request body:

```json
{
  "repo_type": "model",
  "source_handle": "org/repo",
  "content_mode": "mirrored",
  "selected_files": ["UD-Q4_K_XL/model-UD-Q4_K_XL-00001-of-00002.gguf", "…"]
}
```

- `content_mode`: `mirrored` (default) or `pointer` (metadata-only link).
- `selected_files`: optional list of exact selectable GGUF paths. Omit for a
  whole-source import or a pointer. The server rejects unknown paths, partial
  split shards, empty lists and `selected_files` on a pointer (422).
- The size cap measures the selected files plus supporting files, not the full
  repository. The server still enforces it.
- Response is the existing import job payload plus `selectedFiles` and
  `skippedFiles`.

### Authentication

Both endpoints use the normal hub credential (`DS_HUB_TOKEN` or the stored
`dshub_` token), not `DS_HUB_ACCOUNT_TOKEN`. The server requires the caller's
plan/admin entitlement and a hub token with write capability on the source
namespace. The CLI must not duplicate that policy; it maps the server's 401/403/422
to the existing typed errors and hints. The client must never read `HF_*` variables
or contact Hugging Face directly.

## Python SDK (0.2.2)

Add Pydantic models in `src/dualstate_hub/models.py`:

- `HfImportFile` (`path`, `size`)
- `HfImportOption` (`key`, `label`, `quant`, `path`, `size`, `parts`, `files`)
- `HfImportSupport` (`fileCount`, `bytes`)
- `HfImportPreview` (`sourceHandle`, `repoType`, `sha`, `totalFiles`, `totalBytes`,
  `maxRepoBytes`, `quants`, `mmproj`, `mtp`, `support`, `skippedFiles`)

Add methods on `DualStateApi`:

- `preview_hf_import(source_handle, *, repo_type="model") -> HfImportPreview`:
  `GET {hub_endpoint}/api/imports/preview` with `source_handle` and `repo_type`
  query parameters, validated into `HfImportPreview`.
- `import_hf_repo(source_handle, *, repo_type="model", content_mode="mirrored",
  selected_files=None) -> dict[str, Any]`: `POST {hub_endpoint}/api/imports` with
  the body above. Omit `selected_files` when `None`; keep the key absent rather
  than sending `null`.
- A pure selection helper, importable from `dualstate_hub` and reusable by the CLI:
  `select_hf_import_files(preview, *, quants=None, mmproj=None, mtp=None) -> list[str]`
  - `quants`, `mmproj`, `mtp` accept option labels (case-insensitive) or exact
    `key`/`path` values; repeatable values select multiple options.
  - Returns the flattened `files[].path` list in preview order, deduplicated.
  - If `quants` is omitted: a single quant is selected automatically; multiple
    quants are NOT defaulted and raise `ValueError` listing the available labels.
  - If `mmproj` or `mtp` is omitted: a single option is selected automatically;
    multiple options are not selected unless named.
  - Unknown or ambiguous labels raise `ValueError` naming the valid labels.
  - `selected_files` must not be sent for a non-GGUF repository or a pointer.

Update `docs/PYTHON_SDK_GUIDE.md` with a recipe: preview, choose labels, call
`import_hf_repo(..., selected_files=...)`, and print the job response.

## CLI `ds_hub import` (0.2.2)

Add a root command, matching the existing root-level `download` and `upload`
commands:

```text
ds_hub import SOURCE [OPTIONS]
```

Options:

| Option | Meaning |
| :--- | :--- |
| `--repo-type` | `model` (default) or `dataset`. |
| `--quant LABEL` | Quantization label to mirror (repeatable). Must match a preview option label, case-insensitive. |
| `--mmproj LABEL` | Vision projector label to mirror (repeatable). |
| `--mtp LABEL` | MTP head label to mirror (repeatable). |
| `--pointer` | Link metadata only (`content_mode=pointer`); mutually exclusive with selection options. |
| `--list` | Preview the repository files and print the selector without dispatching a job. |
| `--json` | Print the raw preview or job payload. |

### Selection rules

1. `ds_hub import SOURCE --list`: call `preview_hf_import`, print the option table
   (quant label, size, shard count, path; then `mmproj` and `mtp`; plus supporting
   and skipped counts) and exit 0. `--json` prints the full preview payload.
2. `--pointer`: skip the preview selector, POST `content_mode=pointer` with no
   `selected_files`. Passing `--quant`, `--mmproj` or `--mtp` with `--pointer` is a
   usage error (exit 2).
3. Mirrored import:
   - Call `preview_hf_import`.
   - If the source has no `quants`, POST without `selected_files` (non-GGUF path).
   - If the source has one quant, select it automatically.
   - If the source has multiple quants and no `--quant`:
     - On an interactive terminal, show a numbered table with sizes and prompt for
       one or more selections (comma-separated indices or labels; an empty answer
       cancels with exit 1). No extra prompt dependency is required; follow the
       existing `typer` prompt style.
     - On a non-interactive terminal, fail with exit 2 and list the available
       `--quant` labels. Never select every quant by default.
   - Sidecars follow the web defaults: one `mmproj`/`mtp` option is included
     automatically when no flag names that group; multiple options are included
     only when named by `--mmproj`/`--mtp` or selected interactively. Interactive
     terminals may offer the optional sidecar choice after the quant choice.
   - Flatten the chosen options' `files[].path` values into `selected_files` and
     call `import_hf_repo`.
   - Before POST, compare the chosen GGUF size plus `support.bytes` against
     `maxRepoBytes`; if over the limit, print the limit and the measured size and
     exit 1 without dispatching. The server remains authoritative.
4. Human output prints: queued job id, status, message, selected file count and
   selected size. `--json` prints the full response (including `selectedFiles` and
   `skippedFiles`).

Example:

```bash
ds_hub import unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --list
ds_hub import unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF \
  --quant UD-Q4_K_XL --mmproj F16 --mtp Q8_0
ds_hub import unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF \
  --quant UD-Q4_K_XL --json
```

## Errors, exit codes and tests

- Unknown/ambiguous labels and missing quant choice in non-interactive mode:
  usage error, exit code 2, message listing available choices.
- Over-cap selection: exit code 1 with limit and measured size.
- Server 401/403/422: existing `_handle_error` typed error path; add a hint when
  403 is the server's HF-import entitlement refusal (plan/admin policy) and when
  422 names an invalid selection.
- `--offline` / `DS_HUB_OFFLINE` continues to raise `OfflineError` through
  `HttpClient`.
- Tests (mock transport, no network):
  - SDK: preview GET path/params/auth and model parsing; POST body includes exact
    shard paths, omits `selected_files` when `None`, pointer mode; selection
    helper label matching, auto single defaults, multi-quant refusal, shard
    flattening, unknown label error; non-GGUF preview.
  - CLI with the existing `_StubApi` pattern: `import --list`, `--json`, `--quant`
    dispatch payload, multi-quant non-interactive refusal, interactive prompt
    selection, pointer rejection of selection flags, over-cap refusal.
  - Run existing gates: `uv run ruff check .`, `uv run ruff format --check .`,
    `uv run mypy src`, `uv run pytest -q`. Update README/CLI reference only after
    the implementation is verified.

## Release

Target version **0.2.2**: bump `pyproject.toml`, `src/dualstate_hub/_version.py`
and `CHANGELOG.md`, then run the existing release/packaging flow. This spec does
not change the 0.2.0 tag or existing download/upload behavior.
