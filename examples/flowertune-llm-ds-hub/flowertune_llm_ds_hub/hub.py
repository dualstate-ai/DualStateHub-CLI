"""DualState Hub snapshot resolution and adapter publishing.

Adapted from Flower's flowertune-llm example:
https://github.com/adap/flower/tree/main/examples/flowertune-llm
"""

from __future__ import annotations

from pathlib import Path

from dualstate_hub import (
    AnonymousDownloadError,
    AuthError,
    DualStateApi,
    DualStateHubError,
    RepositoryNotFoundError,
    snapshot_download,
)

_SNAPSHOT_CACHE: dict[tuple[str, str, str], Path] = {}


def resolve_snapshot(
    repo_id: str,
    *,
    repo_type: str,
    revision: str = "main",
    config_key: str | None = None,
) -> Path:
    """Download a model or dataset snapshot through the DualState Hub SDK."""
    repo_id = (repo_id or "").strip()
    key = config_key or ("model.name" if repo_type == "model" else "dataset.name")
    if not repo_id:
        raise ValueError(
            f"{key} is empty. Set it under [tool.flwr.app.config] in pyproject.toml "
            f'or pass --run-config "{key}=namespace/name".'
        )
    revision = revision or "main"
    cache_key = (repo_id, repo_type, revision)
    if cache_key in _SNAPSHOT_CACHE:
        return _SNAPSHOT_CACHE[cache_key]
    try:
        path = Path(snapshot_download(repo_id, repo_type=repo_type, revision=revision))
        _SNAPSHOT_CACHE[cache_key] = path
        return path
    except (AuthError, AnonymousDownloadError) as exc:
        raise RuntimeError(
            f"DualState Hub authentication failed for {repo_type} repository '{repo_id}'. "
            "Run `ds_hub auth login --token dshub_...` or export DS_HUB_TOKEN, then retry."
        ) from exc
    except RepositoryNotFoundError as exc:
        raise RuntimeError(
            f"DualState Hub {repo_type} repository '{repo_id}' was not found. Check the ID "
            f"under [tool.flwr.app.config] / --run-config and verify it with "
            f"`ds_hub repo info {repo_id} --repo-type {repo_type}`."
        ) from exc
    except DualStateHubError as exc:
        raise RuntimeError(
            f"Failed to download DualState Hub {repo_type} repository '{repo_id}': {exc}"
        ) from exc


def _validate_output_repo(repo_id: str) -> str:
    repo_id = (repo_id or "").strip()
    if not repo_id:
        raise ValueError(
            "push-to-hub is enabled but output-repo is empty. Set output-repo under "
            "[tool.flwr.app.config] or pass --run-config "
            '"output-repo=your-namespace/flowertune-llm-lora".'
        )
    parts = repo_id.split("/")
    if len(parts) != 2 or not all(part.strip() for part in parts):
        raise ValueError(f"output-repo must be a namespace/name repository id, got {repo_id!r}.")
    return repo_id


def validate_push_target(repo_id: str) -> str:
    """Fail fast when pushing is enabled but the repo id or credentials are missing."""
    repo_id = _validate_output_repo(repo_id)
    try:
        with DualStateApi() as api:
            api.whoami()
    except (AuthError, AnonymousDownloadError) as exc:
        raise RuntimeError(
            "DualState Hub authentication is required to push the LoRA adapter. Run "
            "`ds_hub auth login --token dshub_...` or export DS_HUB_TOKEN, then retry."
        ) from exc
    except DualStateHubError as exc:
        raise RuntimeError(
            f"Could not validate DualState Hub credentials for '{repo_id}': {exc}"
        ) from exc
    return repo_id


def publish_adapter(adapter_dir: Path, repo_id: str, *, private: bool = False) -> dict:
    """Publish a saved LoRA adapter directory as a model repository on DualState Hub."""
    repo_id = _validate_output_repo(repo_id)
    try:
        with DualStateApi() as api:
            api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
            return api.upload_folder(
                str(adapter_dir),
                repo_id,
                repo_type="model",
                commit_message="Upload federated LoRA adapter (flowertune-llm-ds-hub)",
            )
    except (AuthError, AnonymousDownloadError) as exc:
        raise RuntimeError(
            f"DualState Hub authentication failed while pushing to '{repo_id}'. Run "
            "`ds_hub auth login --token dshub_...` or export DS_HUB_TOKEN, then retry."
        ) from exc
    except RepositoryNotFoundError as exc:
        raise RuntimeError(
            f"DualState Hub repository '{repo_id}' was not found while pushing the adapter."
        ) from exc
    except DualStateHubError as exc:
        raise RuntimeError(
            f"Failed to push the LoRA adapter to DualState Hub repository '{repo_id}': {exc}"
        ) from exc
