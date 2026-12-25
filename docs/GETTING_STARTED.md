# Getting started

A five-minute, hands-on tour of `dualstate-hub`: install it, download something
anonymously, log in, reuse the cache offline, and publish your first repository.

DualState Hub™ is a trade mark. Hugging Face is a trade mark of Hugging Face, Inc.
`dualstate-hub` is an independent project and is not affiliated with or endorsed by
Hugging Face.

## 1. Install

Requires Python 3.11 or later.

```bash
pip install dualstate-hub
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv add dualstate-hub
```

If you only want the CLI and do not want Python on the machine at all, standalone
binaries for macOS (`arm64`) and Linux (`amd64`, `arm64`) are attached to each GitHub
release. See [PACKAGING.md](PACKAGING.md) and the
[CLI reference](CLI_REFERENCE.md#standalone-binaries) for the details.

Verify the install:

```bash
ds_hub version
ds_hub --version    # same output, as a root flag
```

## 2. Download without an account

Public repositories need no credentials. Search, then download:

```bash
ds_hub search models "embedding" --limit 5
ds_hub download some-namespace/some-model
```

The second command prints the local snapshot path when it finishes. Files are
verified by SHA-256 digest as they arrive, and the download resumes if it is
interrupted.

To fetch a single file instead of the whole repository:

```bash
ds_hub download some-namespace/some-model config.json --local-dir ./out
```

## 3. Log in for private repositories and uploads

Mint a hub token (`dshub_...`) in the DualState Hub web interface, then:

```bash
ds_hub auth login --token dshub_your_token
ds_hub auth whoami
```

The token is stored in `~/.dualstatehub/credentials.json` with `0600` permissions.
For CI or one-off commands you can instead export `DS_HUB_TOKEN` or pass `--token`.
The client never reads `HF_*` environment variables, so a Hugging Face login on the
same machine is never mixed into DualState Hub requests.

## 4. Cache reuse and offline mode

Downloads are cached under `~/.dualstatehub/cache`, deduplicated by content digest.
Running the same download again costs nothing new on disk and no network transfer for
files that are already cached.

To force cache-only resolution (useful on a plane, an air-gapped machine, or in a
test):

```bash
ds_hub download some-namespace/some-model --local-files-only
# or, for everything in the session:
export DS_HUB_OFFLINE=1
```

Inspect what the cache holds, and clean it up:

```bash
ds_hub cache scan-cache
ds_hub cache delete-cache --dry-run     # preview first
ds_hub cache delete-cache --yes
```

## 5. Create a repository and upload files

```bash
# Create a private model repository under your namespace
ds_hub repo create your-namespace/your-model --private

# Upload a folder (files transfer in parallel, as one commit)
ds_hub upload ./my-model your-namespace/your-model --commit-message "First upload"

# Confirm what landed
ds_hub repo files your-namespace/your-model --recursive
```

For datasets and container repositories add `--repo-type dataset` or
`--repo-type container`. Container repositories are stored and transferred as
artifacts; `ds_hub` never executes them. Training checkpoints use
`--repo-type checkpoint` and are attached to a training run.

## 6. Training runs and checkpoints

A training run groups participants and their checkpoint repositories. Create a run,
let participants join, and push rounds:

```bash
ds_hub run create --title "SmolLM2 FL" --mode simulation --framework federated \
  --metadata integration=flower \
  --base-model dualstate-ai/smollm2-135m --dataset dualstate-ai/flower-tune
ds_hub run join <run-id>
ds_hub checkpoint push ./round-0001 --run <run-id> --repo your-namespace/fl-smollm2-p0 \
  --label round-0001 --metrics ./round-0001/metrics.json
ds_hub run show <run-id>
ds_hub checkpoint uploads your-namespace/fl-smollm2-p0
```

The push writes `run.json` and `round-0001/manifest.json`, uploads weights, configs,
metrics, logs, and diagrams (PNG/PDF), and tags the round. Run members can pull any
round with `ds_hub checkpoint pull your-namespace/fl-smollm2-p0 --revision round-0001`.
The hub stores and relates these artifacts; it does not run training or orchestrate
federated learning. `ds_hub run frameworks` lists the catalogue ids (`trl`,
`pytorch`, `sklearn`, `custom`, `federated`); the legacy `--framework flower` alias
is still accepted. In Python, `dualstate_hub.training` provides
`CheckpointReporter` for plain PyTorch, scikit-learn, custom, and federated loops
and `DualStateCheckpointCallback` for transformers/TRL trainers (see the SDK
guide).

Complete, reproducible trainers with pinned dependencies and reference outputs are
in the [examples catalogue](../examples/README.md): PyTorch MNIST, scikit-learn
Iris, and a dependency-free custom linear regression. Each supports `--dry-run` to
try it without a token.

## 7. Check supply chain evidence

```bash
ds_hub verify your-namespace/your-model
```

This prints the recorded scan status and attestation state for the repository. It is
evidence to review, not a quality or regulatory guarantee. Use `--json` for the full
payload, including digests and the signed envelope.

## Troubleshooting

| Symptom | Likely cause and fix |
| :-- | :-- |
| `Error: ...` mentioning authentication, with a hint to run `ds_hub auth login` | No valid credential. Mint a `dshub_` token in the web interface and log in, or set `DS_HUB_TOKEN`. |
| Repository not found, with a hint about `--repo-type` | Check the `namespace/name` spelling and the repository type: models default to `--repo-type model`, but datasets and containers need their own value. A private repository you cannot see also answers this way. |
| `403` with a quota hint naming a resource | Your plan limit for that resource is reached. Wait for the period to reset or check your plan in the web interface. |
| `429` rate limit | Wait and retry. The client already retried automatically with backoff; the hint shows the server's retry timing when present. |
| `OfflineError` while downloading | The file is not in the local cache and network access is off. Unset `DS_HUB_OFFLINE`, or drop `--local-files-only`, or download the file once while online. |
| Gated repository error | Request access on the repository page in the web interface, then try again. |
| Standalone Linux binary fails with `version 'GLIBC_2.35' not found` | The host glibc is older than the build floor. Use Debian 12, Ubuntu 22.04, or newer, or install with `pip` instead. |
| Standalone binary fails in a hardened container | One-file binaries extract into `/tmp`; a `noexec` or read-only `/tmp` stops them. Use the `pip` or `uv` installation there. |

## Where to go next

- [CONCEPTS.md](CONCEPTS.md): how the hosts, cache, and attestations fit together.
- [CLI_REFERENCE.md](CLI_REFERENCE.md): every command and flag.
- [PYTHON_SDK_GUIDE.md](PYTHON_SDK_GUIDE.md): task-oriented Python cookbook.
- [examples/README.md](../examples/README.md): reproducible training examples catalogue.
- [MIGRATING_FROM_HUGGINGFACE_HUB.md](MIGRATING_FROM_HUGGINGFACE_HUB.md): for users
  coming from `huggingface_hub` or the `hf` CLI.