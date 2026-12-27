"""Run the NVIDIA FLARE quickstart-ds-hub example.

Adapted from NVIDIA FLARE 2.9.2 examples/hello-world/hello-pt (job.py) and
examples/hello-world/hello-huggingface (Apache-2.0):
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-pt
https://github.com/NVIDIA/NVFlare/tree/2.9.2/examples/hello-world/hello-huggingface
"""

from __future__ import annotations

import argparse
import shlex
import sys
from contextlib import chdir
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = EXAMPLE_DIR / "quickstart_ds_hub_nvflare"
TRAIN_SCRIPT = str((PACKAGE_DIR / "client.py").relative_to(EXAMPLE_DIR))

if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from quickstart_ds_hub_nvflare.config import DEFAULT_CONFIG  # noqa: E402

HELP = {
    "num-clients": "Number of simulated client sites (site-1..site-N).",
    "num-rounds": "Number of FLARE FedAvg rounds.",
    "model-name": "DualState Hub model repository id (namespace/name).",
    "model-revision": "Model repository revision.",
    "dataset-name": "DualState Hub dataset repository id (namespace/name).",
    "dataset-revision": "Dataset repository revision.",
    "local-epochs": "Local training epochs per client per round.",
    "batch-size": "Per-site training and evaluation batch size.",
    "max-seq-length": "Tokenization maximum sequence length.",
    "num-labels": "Number of classification labels.",
    "gpu-config": (
        "FLARE SimEnv gpu_config string (e.g. '0,1'); empty uses NVFlare's default "
        "(all visible GPUs, or CPU when none are visible)."
    ),
    "workspace-root": "FLARE SimEnv workspace root directory.",
    "launch-external-process": "Launch each client training script as an external process.",
    "push-to-hub": "Create a DualState Hub run and push per-round metrics and checkpoints.",
    "checkpoint-repo": "Optional checkpoint repository id for --push-to-hub.",
    "run-title": "DualState Hub training run title for --push-to-hub.",
    "run-organization": "Optional DualState Hub organization namespace for --push-to-hub.",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the NVIDIA FLARE quickstart-ds-hub simulation.",
    )
    for key, default in DEFAULT_CONFIG.items():
        flag = f"--{key}"
        if isinstance(default, bool):
            parser.add_argument(
                flag,
                action="store_true",
                default=bool(default),
                help=HELP.get(key),
            )
        else:
            parser.add_argument(
                flag,
                type=type(default),
                default=default,
                help=HELP.get(key),
            )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export the NVFlare job directory instead of running the simulation.",
    )
    parser.add_argument(
        "--export-dir",
        default="./fl_job",
        help="Target directory for --export.",
    )
    return parser


def _import_nvflare():
    # NVFlare's recipe import scans sys.argv for --export/--export-dir and mutates
    # it, so hide the already-parsed flags from that scan.
    argv = sys.argv
    try:
        sys.argv = argv[:1]
        from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
        from nvflare.client.config import ExchangeFormat
        from nvflare.recipe import SimEnv
    finally:
        sys.argv = argv
    return FedAvgRecipe, SimEnv, ExchangeFormat


def build_recipe(args: argparse.Namespace, run_config: dict[str, object]):
    FedAvgRecipe, _, ExchangeFormat = _import_nvflare()
    from quickstart_ds_hub_nvflare.persistor import HubPTFileModelPersistor

    train_script_args = {
        "--num-partitions": args.num_clients,
        "--model-name": args.model_name,
        "--model-revision": args.model_revision,
        "--dataset-name": args.dataset_name,
        "--dataset-revision": args.dataset_revision,
        "--local-epochs": args.local_epochs,
        "--batch-size": args.batch_size,
        "--max-seq-length": args.max_seq_length,
        "--num-labels": args.num_labels,
    }
    train_args = " ".join(
        f"{flag} {shlex.quote(str(value))}" for flag, value in train_script_args.items()
    )
    model_args = {
        "model_name": args.model_name,
        "model_revision": args.model_revision,
        "num_labels": args.num_labels,
    }

    recipe_kwargs = {
        "name": "quickstart-ds-hub-nvflare",
        "min_clients": args.num_clients,
        "num_rounds": args.num_rounds,
        "train_script": TRAIN_SCRIPT,
        "train_args": train_args,
        "launch_external_process": bool(args.launch_external_process),
        "server_expected_format": ExchangeFormat.PYTORCH,
        "key_metric": "val_accuracy",
        "key_metric_mode": "max",
    }
    if args.launch_external_process:
        recipe_kwargs["command"] = f"{sys.executable} -u"

    if args.push_to_hub:
        recipe_kwargs["model"] = None
        recipe_kwargs["model_persistor"] = HubPTFileModelPersistor(
            model={
                "path": "quickstart_ds_hub_nvflare.task.SequenceClassifier",
                "args": model_args,
            },
            allow_numpy_conversion=False,
            run_title=args.run_title,
            checkpoint_repo=args.checkpoint_repo,
            run_organization=args.run_organization,
            num_rounds=args.num_rounds,
            run_config=run_config,
        )
    else:
        recipe_kwargs["model"] = {
            "class_path": "quickstart_ds_hub_nvflare.task.SequenceClassifier",
            "args": model_args,
        }

    recipe = FedAvgRecipe(**recipe_kwargs)
    for module in sorted(PACKAGE_DIR.glob("*.py")):
        recipe.add_client_file(str(module))
        recipe.add_server_file(str(module))
    return recipe


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_config = {key: getattr(args, key.replace("-", "_")) for key in DEFAULT_CONFIG}
    export_dir = Path(args.export_dir).expanduser().resolve()
    workspace_root = Path(args.workspace_root).expanduser().resolve()

    with chdir(EXAMPLE_DIR):
        recipe = build_recipe(args, run_config)
        if args.export:
            recipe.export(str(export_dir))
            print(f"Exported NVFlare job to {export_dir}")
            return

        _, SimEnv, _ = _import_nvflare()
        env = SimEnv(
            num_clients=args.num_clients,
            gpu_config=args.gpu_config or None,
            workspace_root=str(workspace_root),
        )
        run = recipe.execute(env)
    print("Job Status is:", run.get_status())
    print("Result can be found in:", run.get_result())


if __name__ == "__main__":
    main()
