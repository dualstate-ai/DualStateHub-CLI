"""Credential storage and token resolution for DualState Hub."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dualstate_hub.config import HubConfig, load_config


def _credentials_path(home_dir: str | Path | None = None) -> Path:
    cfg = load_config(home_dir=home_dir)
    return cfg.credentials_path


def get_token(
    token: str | None = None,
    *,
    config: HubConfig | None = None,
) -> str | None:
    """Resolve hub token by precedence: explicit arg, DS_HUB_TOKEN, credentials file."""
    if token:
        return token.strip()

    env_token = os.environ.get("DS_HUB_TOKEN")
    if env_token:
        return env_token.strip()

    cred_path = config.credentials_path if config else _credentials_path()
    if not cred_path.exists():
        return None

    try:
        data = json.loads(cred_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    stored = data.get("token") if isinstance(data, dict) else None
    return stored.strip() if isinstance(stored, str) and stored.strip() else None


def save_token(token: str, *, home_dir: str | Path | None = None) -> Path:
    """Store a hub token in credentials.json with 0600 permissions."""
    cred_path = _credentials_path(home_dir)
    cred_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(cred_path.parent, 0o700)
    except OSError:
        pass

    payload = json.dumps({"token": token.strip()}, indent=2) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(cred_path, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
    except Exception:
        raise
    try:
        os.chmod(cred_path, 0o600)
    except OSError:
        pass
    return cred_path


def delete_token(*, home_dir: str | Path | None = None) -> bool:
    """Remove stored credentials from credentials.json. Returns True if removed."""
    cred_path = _credentials_path(home_dir)
    if not cred_path.exists():
        return False
    cred_path.unlink()
    return True
