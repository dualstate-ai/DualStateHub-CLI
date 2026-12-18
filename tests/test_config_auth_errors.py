"""Tests for config, auth, and error mapping."""

from __future__ import annotations

import os
import stat
import warnings
from pathlib import Path

import httpx
import pytest

from dualstate_hub.api import DualStateApi, login, logout
from dualstate_hub.auth import get_token, save_token
from dualstate_hub.config import DEFAULT_ENDPOINT, DEFAULT_OCI_ENDPOINT, load_config
from dualstate_hub.errors import (
    AnonymousDownloadError,
    AuthError,
    ConflictError,
    EntryNotFoundError,
    GatedRepoError,
    OfflineError,
    QuotaExceededError,
    RateLimitError,
    RepositoryNotFoundError,
    UnsupportedFeatureError,
    ValidationError,
)


def test_config_ignores_hf_env_vars(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")
    monkeypatch.setenv("HF_TOKEN", "hf_should_be_ignored")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("DS_HUB_ENDPOINT", raising=False)
    monkeypatch.delenv("DS_HUB_TOKEN", raising=False)
    monkeypatch.delenv("DS_HUB_HOME", raising=False)

    cfg = load_config()
    assert cfg.endpoint == DEFAULT_ENDPOINT
    assert cfg.oci_endpoint == DEFAULT_OCI_ENDPOINT
    assert get_token(config=cfg) is None


def test_token_precedence_and_file_permissions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    home = tmp_path / "dshome"
    cred_path = save_token("dshub_from_file", home_dir=home)
    if os.name == "posix":
        mode = stat.S_IMODE(cred_path.stat().st_mode)
        assert mode == 0o600

    cfg = load_config(home_dir=home)
    monkeypatch.delenv("DS_HUB_TOKEN", raising=False)
    assert get_token(config=cfg) == "dshub_from_file"

    monkeypatch.setenv("DS_HUB_TOKEN", "dshub_from_env")
    assert get_token(config=cfg) == "dshub_from_env"
    assert get_token("dshub_explicit", config=cfg) == "dshub_explicit"


def test_login_and_logout(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/whoami-v2"
        assert request.headers["Authorization"] == "Bearer dshub_valid"
        assert "token=" not in str(request.url)
        return httpx.Response(
            200,
            json={"name": "alice", "auth": {"accessToken": {"role": "write"}}},
        )

    transport = httpx.MockTransport(handler)
    identity = login("dshub_valid", home_dir=tmp_path, transport=transport)
    assert identity["name"] == "alice"
    assert (tmp_path / "credentials.json").exists()

    assert logout(home_dir=tmp_path) is True
    assert not (tmp_path / "credentials.json").exists()
    assert logout(home_dir=tmp_path) is False


def test_error_mapping_and_rate_limit_retry() -> None:
    attempts = {"429": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/models/missing/repo":
            return httpx.Response(404, json={"error": "Not found"})
        if path == "/api/models/ns/repo/tree/main":
            return httpx.Response(
                404,
                headers={"X-Error-Code": "EntryNotFound"},
                json={"error": "Path missing"},
            )
        if path == "/api/models/ns/quota/revision/main":
            return httpx.Response(
                403,
                headers={
                    "x-usage-resource": "bandwidth",
                    "x-usage-period": "monthly",
                    "x-usage-reset-at": "2027-01-01T00:00:00Z",
                },
                json={"error": "Quota exceeded"},
            )
        if path == "/api/models/ns/gated":
            return httpx.Response(403, json={"error": "Gated repository"})
        if path == "/api/models/ns/anon":
            return httpx.Response(403, json={"error": "Anonymous download disabled"})
        if path == "/api/models/ns/unauth":
            return httpx.Response(
                401,
                headers={"WWW-Authenticate": "Bearer"},
                json={"error": "Invalid token"},
            )
        if path == "/api/models/ns/conflict":
            return httpx.Response(409, json={"error": "Conflict"})
        if path == "/api/models/ns/invalid":
            return httpx.Response(422, json={"error": "Invalid sort"})
        if path == "/api/models/ns/unsupported":
            return httpx.Response(501, json={"error": "Xet unsupported"})
        if path == "/api/models/ns/retry":
            attempts["429"] += 1
            if attempts["429"] < 2:
                return httpx.Response(
                    429, headers={"Retry-After": "0"}, json={"error": "slow down"}
                )
            return httpx.Response(
                200,
                headers={"x-subscription-warning": "Approaching plan limit"},
                json={"id": "ns/retry"},
            )
        if path == "/api/models/ns/always429":
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "too many"})
        return httpx.Response(500, json={"error": "unexpected"})

    api = DualStateApi(token="dshub_test", transport=httpx.MockTransport(handler))
    api.http.max_retries = 2

    with pytest.raises(RepositoryNotFoundError):
        api.repo_info("missing/repo")

    with pytest.raises(EntryNotFoundError):
        api.list_repo_tree("ns/repo")

    with pytest.raises(QuotaExceededError) as exc_info:
        api.repo_info("ns/quota", revision="main")
    assert exc_info.value.resource == "bandwidth"
    assert exc_info.value.period == "monthly"

    with pytest.raises(GatedRepoError):
        api.repo_info("ns/gated")

    with pytest.raises(AnonymousDownloadError):
        api.repo_info("ns/anon")

    with pytest.raises(AuthError):
        api.repo_info("ns/unauth")

    with pytest.raises(ConflictError):
        api.repo_info("ns/conflict")

    with pytest.raises(ValidationError):
        api.repo_info("ns/invalid")

    with pytest.raises(UnsupportedFeatureError):
        api.repo_info("ns/unsupported")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        info = api.repo_info("ns/retry")
        assert info.id == "ns/retry"
        assert any("Approaching plan limit" in str(w.message) for w in caught)

    with pytest.raises(RateLimitError):
        api.repo_info("ns/always429")


def test_offline_mode_blocks_network(tmp_path: Path) -> None:
    api = DualStateApi(offline=True, cache_dir=tmp_path)
    with pytest.raises(OfflineError):
        api.whoami()
    with pytest.raises(OfflineError):
        api.ds_hub_download("ns/model", "config.json")
