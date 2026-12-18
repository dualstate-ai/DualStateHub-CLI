"""Configuration and environment variable resolution for DualState Hub."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ENDPOINT = "https://registry.dualstate.eu"
DEFAULT_OCI_ENDPOINT = "https://oci.dualstate.eu"
DEFAULT_HUB_ENDPOINT = "https://hub.dualstate.eu"
DEFAULT_HOME_DIR = Path.home() / ".dualstatehub"


def _is_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class HubConfig:
    """Resolved client configuration from arguments and DS_* environment variables."""

    endpoint: str
    oci_endpoint: str
    hub_endpoint: str
    home_dir: Path
    cache_dir: Path
    offline: bool

    @property
    def hub_cache_dir(self) -> Path:
        """Return the HF-compatible cache directory ($DS_CACHE_DIR/hub)."""
        return self.cache_dir / "hub"

    @property
    def credentials_path(self) -> Path:
        """Return the credentials file path ($DS_HUB_HOME/credentials.json)."""
        return self.home_dir / "credentials.json"


def load_config(
    endpoint: str | None = None,
    oci_endpoint: str | None = None,
    hub_endpoint: str | None = None,
    home_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    offline: bool | None = None,
) -> HubConfig:
    """Resolve configuration using explicit arguments and DS_* environment variables."""
    resolved_endpoint = (endpoint or os.environ.get("DS_HUB_ENDPOINT") or DEFAULT_ENDPOINT).rstrip(
        "/"
    )
    resolved_oci = (oci_endpoint or os.environ.get("DS_HUB_OCI") or DEFAULT_OCI_ENDPOINT).rstrip(
        "/"
    )
    resolved_hub = (
        hub_endpoint or os.environ.get("DS_HUB_ACCOUNT_ENDPOINT") or DEFAULT_HUB_ENDPOINT
    ).rstrip("/")

    raw_home = home_dir or os.environ.get("DS_HUB_HOME")
    resolved_home = Path(raw_home).expanduser() if raw_home else DEFAULT_HOME_DIR

    raw_cache = cache_dir or os.environ.get("DS_CACHE_DIR")
    resolved_cache = Path(raw_cache).expanduser() if raw_cache else resolved_home / "cache"

    resolved_offline = (
        offline if offline is not None else _is_truthy(os.environ.get("DS_HUB_OFFLINE"))
    )

    return HubConfig(
        endpoint=resolved_endpoint,
        oci_endpoint=resolved_oci,
        hub_endpoint=resolved_hub,
        home_dir=resolved_home,
        cache_dir=resolved_cache,
        offline=resolved_offline,
    )
