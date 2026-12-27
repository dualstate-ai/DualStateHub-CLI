---
tags: [quickstart, fl, nvflare, llm, nlp, sentiment]
dataset: [IMDB]
framework: [nvflare, transformers, dualstate-hub]
---

# NVIDIA FLARE quickstart with DualState Hub

This example runs a two-site NVIDIA FLARE simulation that fine-tunes a
sequence-classification model (`prajjwal1/bert-tiny` by default) on an
IMDB-style dataset. Every model, tokenizer, and dataset snapshot is downloaded
through the DualState Hub SDK; nothing is fetched from `huggingface.co`.

NVIDIA FLARE 2.9.2 simulation runs natively on Linux AMD GPUs with the ROCm
7.2 PyTorch build; no NVIDIA GPU is required.

The example uses NVIDIA FLARE 2.9.2's current APIs:

- `nvflare.app_opt.pt.recipes.fedavg.FedAvgRecipe` with `SimEnv` for simulation
  and `recipe.export(...)` for a portable job directory.
- The classic Client API (`import nvflare.client as flare`) with an explicit
  `flare.init()` / `flare.receive()` / `flare.send(...)` loop.
- A custom server-side `PTFileModelPersistor` subclass (`HubPTFileModelPersistor`)
  that captures per-client contributions and the aggregated global model on
  NVFlare events, then optionally reports each round to DualState Hub.

## Set up

Run the commands from this directory:

```bash
cd examples/quickstart-ds-hub-nvflare
uv sync --extra cpu    # CPU build
# uv sync --extra cuda  # CUDA build
# uv sync --extra rocm  # ROCm 7.2 PyTorch build for Linux AMD GPUs
# or: pip install -e .
```

The Python version must be 3.11 or newer. The base dependency set includes
`nvflare>=2.9.2,<2.10`, `dualstate-hub`, `torch`, `transformers`, and
`datasets`. The `cpu`, `cuda`, and `rocm` extras select the PyTorch wheel index
and are mutually exclusive.

## Authenticate to DualState Hub

Public mirrored snapshots such as `prajjwal1/bert-tiny` and `stanfordnlp/imdb`
download without a token. Private repositories and `--push-to-hub` uploads
require authentication: mint a `dshub_...` token in the DualState Hub web
interface and either store it or export it in the shell:

```bash
ds_hub auth login --token dshub_...
# or: export DS_HUB_TOKEN=dshub_...
```

The SDK reads only its own `DS_HUB_*` variables and never reads `HF_*`. If a
repository is missing or credentials are invalid, the example fails with an
actionable message instead of falling back to Hugging Face Hub.

## NVIDIA FLARE on AMD ROCm

NVIDIA FLARE 2.9.2 simulation runs end-to-end on Linux AMD GPUs with the ROCm
7.2 PyTorch build, no NVIDIA GPU required. This example works on ROCm out of
the box because:

- It depends on plain `nvflare>=2.9.2,<2.10`, never `nvflare[PT]` or
  `nvflare[app-opt]` (which pull PyPI CUDA wheels), and selects PyTorch from
  explicit wheel indexes through mutually exclusive `--extra rocm`,
  `--extra cuda`, and `--extra cpu` extras.
- Multi-GPU simulation with `--gpu-config 0,1` assigns one GPU per simulated
  site via `CUDA_VISIBLE_DEVICES`, which ROCm PyTorch honors directly; each
  site trains on its assigned AMD GPU as local `cuda:0`.
- The full federated simulation path (DualState Hub snapshots, `FedAvgRecipe`,
  per-site curves, and immutable per-round Hub checkpoints) runs identically on
  AMD ROCm, NVIDIA CUDA, and CPU.

## Run the simulation

Default CPU run with two simulated sites and five rounds:

```bash
uv run --extra cpu python job.py
```

Run on Linux AMD GPUs with the ROCm build:

```bash
uv run --extra rocm python job.py --gpu-config 0,1
```

`--gpu-config` is passed directly to `SimEnv`. When it is empty, NVFlare uses
its default: all visible GPUs are available to every site, or CPU runs when no
GPUs are visible. To force CPU execution in an environment where GPUs are
visible, run `CUDA_VISIBLE_DEVICES= python job.py`. Pass
`--launch-external-process` to launch each site's training script as a separate
Python process instead of running it in-process.

Point at different snapshots with `--model-name`, `--model-revision`,
`--dataset-name`, and `--dataset-revision`, for example:

```bash
uv run --extra cpu python job.py \
  --num-clients 2 --num-rounds 3 \
  --model-name prajjwal1/bert-tiny --model-revision main \
  --dataset-name stanfordnlp/imdb --dataset-revision main
```

All options and defaults are listed by `python job.py --help` (no ML
dependencies are required to render the help output).

| Option | Default | Purpose |
| :-- | :-- | :-- |
| `--num-clients` | `2` | Simulated sites named `site-1..site-N` |
| `--num-rounds` | `5` | FedAvg rounds |
| `--model-name` | `prajjwal1/bert-tiny` | DualState Hub model repository |
| `--model-revision` | `main` | Model revision |
| `--dataset-name` | `stanfordnlp/imdb` | DualState Hub dataset repository |
| `--dataset-revision` | `main` | Dataset revision |
| `--local-epochs` | `1` | Local epochs per site per round |
| `--batch-size` | `32` | Per-site batch size |
| `--max-seq-length` | `256` | Tokenization max length |
| `--num-labels` | `2` | Classification labels |
| `--gpu-config` | `""` | `SimEnv` GPU assignment string; empty uses NVFlare's default (all visible GPUs, or CPU when none are visible) |
| `--workspace-root` | `/tmp/nvflare/simulation` | Simulation workspace root |
| `--launch-external-process` | `false` | Launch trainers as external processes |
| `--push-to-hub` | `false` | Create a DualState Hub run and push each round |
| `--checkpoint-repo` | `""` | Optional checkpoint repo for `--push-to-hub` |
| `--run-title` | `NVIDIA FLARE quickstart-ds-hub` | Training run title |
| `--run-organization` | `""` | Optional organization namespace |
| `--export` | `false` | Export a job directory instead of running |
| `--export-dir` | `./fl_job` | Export target directory |

### Site partition mapping

Each simulated site is named `site-1..site-N`. `client.py` derives its data
partition from the site name (`site-1` uses partition 0) and fails with an
actionable error when the site name does not match `site-<n>` within
`num-clients`. The dataset snapshot is split IID across the sites, and each
site splits its partition 80/20 into local train and eval loaders.

### Workspace outputs

The simulation writes its workspace under
`<workspace-root>/quickstart-ds-hub-nvflare/`. Server-side artifacts are in
`server/simulate_job/`:

- `app_server/FL_global_model.pt`: latest aggregated global model.
- `app_server/best_FL_global_model.pt`: best global model selected by NVFlare's
  `IntimeModelSelector` on `val_accuracy` (higher is better); selection starts
  from round 1 because round 0 is skipped.
- `metrics/round_metrics.jsonl`: one record per round with per-site and
  aggregated metrics.
- `metrics/metrics_summary.json`: final aggregated metrics and best-round
  selection info.

Round semantics: FLARE rounds are 0-based. In round 0 each site evaluates the
untrained initial model before its local training step, so round 0's
validation metrics describe the initial model. `IntimeModelSelector` skips
round 0 (`current_round == 0`) and begins selecting `best_FL_global_model.pt`
from round 1 onward, so `--num-rounds 2` or more is required to produce it.

## Push runs to DualState Hub

Add `--push-to-hub` to create a federated `simulation` training run and upload
one immutable checkpoint per aggregated global round:

```bash
uv run --extra cpu python job.py --num-clients 2 --num-rounds 2 --push-to-hub \
  --checkpoint-repo your-namespace/quickstart-ds-hub-nvflare
```

Authentication follows the same `ds_hub auth login` or `DS_HUB_TOKEN` rules.
When `--checkpoint-repo` is omitted, the default repository is
`<run namespace>/example-quickstart-ds-hub-nvflare`. A checkpoint repository is
attached to one run and labels are immutable, so pass a fresh
`--checkpoint-repo` for each live run.

What the Hub run records:

- Run metadata: `integration="nvflare"`, `example="quickstart-ds-hub-nvflare"`,
  `rounds=<num-rounds>`, `primary_metric="val_accuracy"`.
- Round labels: FLARE round `r` (0-based) maps to hub round `r + 1` and label
  `round-{r + 1:04d}`. Each uploaded checkpoint config records `flare_round: r`
  so the 0-based FLARE round is unambiguous.
- Root metrics: the per-step training curve averages each site's local
  `step-metrics` by local step; aggregated `val_loss` and `val_accuracy` are
  attached to the final step row. If no site sends step metrics, the aggregated
  metrics are logged at step 1.
- Per-site node curves: each site's stable id (`site-1`, `site-2`) is logged
  with `CheckpointReporter.log_node`, producing
  `nodes/<site>/history.csv` and `nodes/<site>/summary.json` declared as
  `metric` artifacts. Invalid site ids are skipped; duplicate ids merge.
- Round weights: each site reports `NUM_STEPS_CURRENT_ROUND` equal to its local
  training sample count, so NVFlare's metric aggregation weights sites by local
  samples.
- Checkpoint files: `model.pt` with the aggregated global state dict and
  `config.json` from the loaded Hugging Face model config.

Uploads are synchronous: `CheckpointReporter` uses `fail_on_error=True` so a
failed Hub upload fails the round visibly rather than being silently dropped.
Deployed sites that need uploads off the training critical path can switch the
reporter construction to `background=True` and inspect `reporter.errors`.

## Export and deploy outside the simulation

Export a portable job directory instead of running the simulation:

```bash
uv run --extra cpu python job.py --export --export-dir ./fl_job --push-to-hub
```

The exported job bundles the `quickstart_ds_hub_nvflare` package under
`app/custom/quickstart_ds_hub_nvflare/` on both server and client apps, and
keeps the client training script path package-relative
(`quickstart_ds_hub_nvflare/client.py`). Submit it to a deployed NVFlare system
with the standard job CLI:

```bash
nvflare job submit -j ./fl_job
```

Use the same `--push-to-hub` flag on the exporting machine; the server-side
persistor creates the Hub run when the job starts. Pass NVFlare `--export`
system flags to `job.py` directly; the script parses them with argparse and
calls `recipe.export(...)` itself.

## Caveats

- Some NVIDIA FLARE GPU features are NVIDIA-only: GPU-id validation and NVML
  metrics rely on `nvidia-smi`, and Docker-based POC mode, confidential
  computing, and bitsandbytes quantization assume NVIDIA GPUs. The simulation
  with `--gpu-config` works with the ROCm PyTorch build on Linux AMD GPUs.
- NVFlare's default FedAvg workflow overwrites `FL_global_model.pt` every
  round. This example's persistor snapshots each aggregated round to DualState
  Hub before the next round overwrites it, keeping immutable `round-NNNN`
  checkpoints in the Hub.

## Attribution

This example is adapted from NVIDIA FLARE 2.9.2's `hello-pt` and
`hello-huggingface` examples, with the DualState Hub reporting layout sharing
the conventions of the Flower `quickstart-ds-hub` example in this repository:

- https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-pt
- https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-huggingface

NVIDIA FLARE examples are licensed under the Apache License 2.0; see
[LICENSE](LICENSE).
