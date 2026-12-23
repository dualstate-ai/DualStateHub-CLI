# Concepts

This guide explains, in plain terms, how DualState Hub is put together and how the
`dualstate_hub` Python library and the `ds_hub` CLI use it. No prior knowledge of
container registries is assumed.

DualState Hub™ is a trade mark. Hugging Face is a trade mark of Hugging Face, Inc.
`dualstate-hub` is an independent project and is not affiliated with or endorsed by
Hugging Face.

## The short version

DualState Hub stores and serves machine learning artifacts: models, datasets, and
container repositories. Two designs shape everything else:

1. **Repository metadata lives behind an HTTP API that speaks the same shapes as the
   Hugging Face Hub API.** Names, revisions, file listings, search, and repository
   settings all follow the [Hugging Face Hub API](https://huggingface.co/docs/hub/api)
   conventions. If you have used `huggingface_hub` or the `hf` CLI before, the request
   and response shapes will be familiar. See
   [MIGRATING_FROM_HUGGINGFACE_HUB.md](MIGRATING_FROM_HUGGINGFACE_HUB.md) for the exact
   mapping.
2. **File bytes move over the OCI Distribution Spec**, the same protocol container
   registries use. That is what makes large files practical: transfers are chunked,
   resumable, and verified byte for byte. Details below.

## The three hosts

DualState Hub runs three hosts. Each has one job, and the client talks to all three
without you configuring anything:

| Host | Job |
| :-- | :-- |
| `https://hub.dualstate.eu` | The web interface and the account plane: login, account settings, hub tokens, organizations, plans. |
| `https://registry.dualstate.eu` | The repository control plane: create, delete, list, search, file listings, revisions, and single-file downloads. This is the Hugging Face compatible surface. |
| `https://oci.dualstate.eu` | The OCI distribution plane: the actual upload and download of file bytes, under `/v2/`. |

A download touches two of them: the control plane tells the client which revision to
fetch and which files it contains, and the distribution plane streams the file bytes.
An upload is the reverse. You can override all three hosts with environment variables
(see [CLI_REFERENCE.md](CLI_REFERENCE.md#environment-variables)) if you ever need to.

## Why two planes: metadata API plus OCI data plane

The Hugging Face Hub API is good at describing repositories: what files exist, at
which revision, under which name. It was never designed to be a fast, resumable bulk
file transfer protocol for multi-gigabyte artifacts.

The [Open Container Initiative (OCI) Distribution
Spec](https://github.com/opencontainers/distribution-spec) was designed exactly for
that, because it is the protocol every container registry already speaks. DualState
Hub reuses it for file bytes and gets four properties for free:

- **Chunked transfers.** A file is uploaded in pieces, so an interrupted upload does not
  restart from zero.
- **Resumable downloads.** Downloads use
  [HTTP Range requests (RFC 9110, section 14)](https://datatracker.ietf.org/doc/html/rfc9110#section-14):
  if a connection drops at 60 percent, the client asks for the remaining 40 percent
  instead of starting over.
- **SHA-256 digest verification.** Every file is identified by its
  [SHA-256](https://en.wikipedia.org/wiki/SHA-2) digest, and the client verifies the
  digest of what it downloaded. A file that does not match its digest is never treated
  as complete.
- **Content addressing.** The same bytes always have the same digest, which is what
  makes the local cache below possible.

The client implements the OCI distribution protocol natively in Python. It does not
shell out to `docker`, `oras`, `crane`, `git`, or `git-lfs`, and it never executes
anything it downloads (see "Container repositories" below).

## Repository types

Every repository on DualState Hub is one of four types:

| Type | Use | `--repo-type` value |
| :-- | :-- | :-- |
| `model` | Model weights, configs, tokenizers, and card files. | `model` (default) |
| `dataset` | Datasets and their documentation. | `dataset` |
| `container` | Container images, stored and transferred as artifacts. | `container` |
| `checkpoint` | Training checkpoints and run artifacts, uploaded in immutable rounds. | `checkpoint` |

**Container repositories are artifacts, never executables.** `ds_hub` lists, uploads,
downloads, tags, and manages them as registry content. It does not run container image
layers on your machine, on any platform. If you want to run an image locally, that is
a job for a container runtime such as Docker or Podman, with the image pulled from the
registry separately.

## Training runs and checkpoints

A training run is a lightweight record (`run_...`) that groups a base model, optional
datasets, a list of members, and one or more checkpoint repositories. It is owned by a
personal or organization namespace and readable by its members, the owning namespace,
and administrators; there is no public run page. Participants join with
`ds_hub run join`.

A checkpoint repository (`repo_type="checkpoint"`, URL prefix `/checkpoints/`) is a
git-backed repository attached to exactly one run. Uploads are append-only label
directories (`round-0001/`, `step-000500/`, …) declared by a `round-0001/manifest.json`
and a root `run.json`, written for you by `push_checkpoint` or the trainer callback.
Each label is tagged so it resolves like any other revision, and existing label
directories are immutable. Checkpoint repositories default to private; run members can
read each other's attached repositories, but only the owning namespace can write. They
are excluded from public search, the catalogue, and public showcases, and raw `git push`
is refused — use the API/OCI upload path or the CLI.

DualState Hub is complementary to Hugging Face and Flower Labs. It stores and relates
training artifacts and runs; it does not orchestrate training or federated learning,
schedule jobs, or partition datasets. A trainer or Flower client uploads its own
outputs, and the hub keeps the record.

## Revisions: branches, tags, and commit shas

A repository revision is a git commit under the hood. You address revisions the same
way you would in git or on the Hugging Face Hub:

- **Branches**, with `main` as the default.
- **Tags**, for named snapshots such as `v1.0`.
- **Commit shas**, the 40 hex character id of an exact revision.

`ds_hub download --revision v1.0` and `api.snapshot_download(..., revision="main")`
take any of the three. The cache records which ref points at which commit, so moving a
branch does not corrupt an existing snapshot.

## The content-addressed local cache

Downloads land in a local cache under `~/.dualstatehub/cache` (override with
`DS_CACHE_DIR`). The layout follows the `huggingface_hub` cache convention:

```text
~/.dualstatehub/cache/hub/
└── models--namespace--name/
    ├── refs/            # which branch or tag points at which commit
    ├── snapshots/       # one directory per commit; files here are symlinks
    └── blobs/           # the actual bytes, stored once per sha256 digest
```

Three consequences matter in practice:

- **Deduplication.** A file is stored once per digest. Ten revisions that share an
  unchanged 2 GB weights file download that file once.
- **Reuse across tools.** Because the layout is the `huggingface_hub` one, libraries
  such as `transformers` can load a model that `ds_hub` cached, when their endpoints
  point at DualState Hub. See
  [MIGRATING_FROM_HUGGINGFACE_HUB.md](MIGRATING_FROM_HUGGINGFACE_HUB.md#pointing-transformers-and-datasets-at-dualstate-hub).
- **Offline runs.** `ds_hub download --local-files-only`, the SDK's
  `local_files_only=True`, and `DS_HUB_OFFLINE=1` all resolve from the cache without
  touching the network. Download once on a connected machine, run offline later.

`ds_hub cache scan-cache` reports what the cache holds and how much is reclaimable;
`ds_hub cache delete-cache` removes matching entries or dangling blobs.

## Supply chain evidence: scanning and signed attestations

DualState Hub records supply chain evidence for repository revisions:

- **Scans.** Each revision passes through a security scan pipeline. The pipeline
  records a status per revision, and the client can read it.
- **Signed attestations.** Where an attestation exists, it is a signed statement
  (in the [in-toto](https://in-toto.io/) lineage style, published as an
  [OCI 1.1](https://github.com/opencontainers/image-spec) referrer) binding a
  revision's content digest to what the scans measured. The signature can be
  verified independently of the hub.

`ds_hub verify namespace/name` reads this evidence and prints a summary; `--json`
returns the full payload, including the digest, the status, and the signed attestation
envelope.

**What this evidence is, and is not.** It is a record of what was measured and what
was signed: content digests, scan results, and the attestation envelope. It is not a
quality guarantee, a performance claim, or a regulatory statement of any kind. Read
it as the evidence your review process asks for, and apply your own judgment on top
of it.

## Authentication: tokens, grants, and precedence

- **Hub tokens** start with `dshub_`. You mint them in the DualState Hub web
  interface. This is the primary credential for `ds_hub`, the git interface, and CI.
- **Login.** `ds_hub auth login --token dshub_...` validates the token and stores it
  in `~/.dualstatehub/credentials.json` with `0600` permissions. `ds_hub auth logout`
  removes the stored copy; revoking the token itself happens in the web interface.
- **Precedence.** An explicit `--token` argument wins over `DS_HUB_TOKEN`, which wins
  over the stored credentials file.
- **Namespace grants.** A hub token can be account-wide or narrowed to specific
  namespaces with grants. A scoped token only sees what its grants allow.
- **Account tokens.** Organization management and token minting through the API use a
  separate session token from the account plane, passed as `DS_HUB_ACCOUNT_TOKEN`.
  The CLI's `ds_hub orgs` commands and the SDK's `create_hub_token` need it.
- **No `HF_*` variables.** The client reads only its own `DS_HUB_*` and `DS_*`
  environment variables. It never reads `HF_TOKEN` or any other Hugging Face
  variable, so a Hugging Face login on the same machine cannot leak into DualState
  Hub requests.

## Plans and quotas

Hub plans cap usage (for example, storage or transfer volume per period). When a
quota blocks an operation, the registry answers with HTTP 403 and usage headers, and
the client raises `QuotaExceededError` carrying the resource, period, and reset time.
The CLI prints those details as a hint. Rate limits answer with HTTP 429; the client
backs off and retries automatically, and surfaces `RateLimitError` with the
server's retry timing if the limit persists.

## Glossary

| Term | Meaning |
| :-- | :-- |
| [OCI Distribution Spec](https://github.com/opencontainers/distribution-spec) | The open protocol for pushing and pulling content (blobs and manifests) to and from a registry. DualState Hub uses it for all file bytes. |
| [OCI Image Spec 1.1](https://github.com/opencontainers/image-spec) | The manifest format DualState Hub uses to describe a repository revision as a set of layers, one per file. |
| [HTTP Range (RFC 9110)](https://datatracker.ietf.org/doc/html/rfc9110#section-14) | The HTTP feature that lets a client request a byte range of a resource, which is what makes downloads resumable. |
| [SHA-256](https://en.wikipedia.org/wiki/SHA-2) | The hash function behind every content digest in the system. Identical bytes produce identical digests. |
| [in-toto](https://in-toto.io/) | The open framework for supply chain attestations: signed statements that bind artifacts to the steps that produced them. |
| Content-addressed storage | Storing data under the digest of its content, so identical data is stored once and integrity is checkable. |
| Control plane | The Hugging Face compatible metadata API on `registry.dualstate.eu`: repository and revision bookkeeping, not file bytes. |
| Data plane | The OCI distribution endpoints on `oci.dualstate.eu`: the actual blob upload and download. |
| Hub token | The `dshub_` credential minted in the web interface; the primary machine credential. |
| Attestation | A signed statement about a revision's content and scan evidence. Evidence to review, not a guarantee. |