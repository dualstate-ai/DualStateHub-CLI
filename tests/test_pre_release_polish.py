"""Tests for Section 7 pre-release hardening and ergonomics."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest

import dualstate_hub
from dualstate_hub.api import DualStateApi
from dualstate_hub.cache import read_ref, repo_cache_dir, scan_cache, write_ref
from dualstate_hub.errors import RateLimitError, parse_retry_after, raise_for_status
from dualstate_hub.http import DEFAULT_TIMEOUT, HttpClient, _retry_after_seconds


def test_http_client_default_and_override_timeouts() -> None:
    default_client = HttpClient()
    assert default_client._client.timeout == DEFAULT_TIMEOUT
    assert default_client._client.timeout.connect == 10.0
    assert default_client._client.timeout.read == 60.0
    assert default_client._client.timeout.write == 120.0
    assert default_client._client.timeout.pool == 10.0
    default_client.close()

    float_client = HttpClient(timeout=15.0)
    assert float_client._client.timeout == httpx.Timeout(15.0)
    float_client.close()

    custom = httpx.Timeout(connect=1.0, read=2.0, write=3.0, pool=4.0)
    custom_client = HttpClient(timeout=custom)
    assert custom_client._client.timeout == custom
    custom_client.close()

    none_client = HttpClient(timeout=None)
    assert none_client._client.timeout == httpx.Timeout(None)
    none_client.close()


def test_write_timeout_retried_on_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("dualstate_hub.http.time.sleep", lambda _: None)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.WriteTimeout("stalled write", request=request)
        return httpx.Response(202)

    client = HttpClient(transport=httpx.MockTransport(handler), max_retries=2)
    resp = client.request(
        "PATCH", "https://oci.dualstate.eu/v2/ns/m/blobs/uploads/u1", content=b"x"
    )
    assert resp.status_code == 202
    assert calls["n"] == 2
    client.close()


def test_parse_retry_after_seconds_and_http_date() -> None:
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("  ") is None
    assert parse_retry_after("12.5") == 12.5
    assert parse_retry_after("-3") == 0.0
    assert parse_retry_after("not-a-date") is None

    future = datetime.now(timezone.utc) + timedelta(seconds=30)
    parsed_future = parse_retry_after(format_datetime(future, usegmt=True))
    assert parsed_future is not None
    assert 20.0 <= parsed_future <= 35.0

    past = datetime.now(timezone.utc) - timedelta(seconds=30)
    assert parse_retry_after(format_datetime(past, usegmt=True)) == 0.0

    # Shared by raise_for_status and HttpClient._retry_after_seconds
    resp = httpx.Response(429, headers={"Retry-After": format_datetime(future, usegmt=True)})
    assert _retry_after_seconds(resp) is not None
    with pytest.raises(RateLimitError) as exc_info:
        raise_for_status(resp)
    assert exc_info.value.retry_after is not None
    assert 20.0 <= exc_info.value.retry_after <= 35.0


def test_atomic_write_ref_and_scan_cache_ignores_tmp(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    repo_dir = repo_cache_dir("ns/model", "model", cache_dir=cache_dir)

    write_ref(repo_dir, "main", "commit1")
    write_ref(repo_dir, "main", "commit2")
    write_ref(repo_dir, "feature/v1", "commit2")
    assert read_ref(repo_dir, "main") == "commit2"
    assert read_ref(repo_dir, "feature/v1") == "commit2"

    # Leftover .tmp file under refs/ should be ignored by scan_cache
    refs_dir = repo_dir / "refs"
    (refs_dir / ".main.stale.tmp").write_text("stale", encoding="utf-8")
    assert not [p for p in refs_dir.rglob("*.tmp") if p.name != ".main.stale.tmp"]

    snap_dir = repo_dir / "snapshots" / "commit2"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "config.json").write_text("{}", encoding="utf-8")

    scan = scan_cache(cache_dir)
    assert len(scan.repos) == 1
    assert scan.repos[0].revisions[0].refs == ["feature/v1", "main"]


def test_keyboard_interrupt_cancels_oci_upload_single_attempt(tmp_path: Path) -> None:
    events: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        events.append(f"{request.method} {request.url.path}")
        if request.method == "HEAD":
            return httpx.Response(404)
        if request.method == "POST" and request.url.path.endswith("/blobs/uploads/"):
            return httpx.Response(202, headers={"Location": "/v2/ns/m/blobs/uploads/u1"})
        if request.method == "PATCH":
            raise KeyboardInterrupt
        if request.method == "DELETE":
            # Even if DELETE returns 503, single-attempt cancel must not retry.
            return httpx.Response(503)
        return httpx.Response(404)

    api = DualStateApi(token="dshub_test", transport=httpx.MockTransport(handler))
    with pytest.raises(KeyboardInterrupt):
        api.oci.upload_blob_bytes("ns/m", b"hello", None)
    assert events.count("DELETE /v2/ns/m/blobs/uploads/u1") == 1

    events.clear()
    payload = tmp_path / "model.bin"
    payload.write_bytes(b"payload-bytes")
    with pytest.raises(KeyboardInterrupt):
        api.oci.upload_blob_file("ns/m", payload, None)
    assert events.count("DELETE /v2/ns/m/blobs/uploads/u1") == 1
    api.close()


def test_upload_folder_path_in_repo_and_scoped_delete_patterns(tmp_path: Path) -> None:
    src = tmp_path / "weights_dir"
    src.mkdir()
    (src / "a.bin").write_bytes(b"aaa")

    existing_manifest = {
        "schemaVersion": 2,
        "layers": [
            {
                "mediaType": "application/octet-stream",
                "digest": "sha256:" + hashlib.sha256(b"readme").hexdigest(),
                "size": 6,
                "annotations": {"org.opencontainers.image.title": "README.md"},
            },
            {
                "mediaType": "application/octet-stream",
                "digest": "sha256:" + hashlib.sha256(b"old").hexdigest(),
                "size": 3,
                "annotations": {"org.opencontainers.image.title": "sub/old.bin"},
            },
        ],
    }
    pushed_manifest: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/":
            return httpx.Response(200)
        if path == "/token":
            return httpx.Response(200, json={"token": "tok"})
        if request.method == "GET" and "/manifests/" in path:
            return httpx.Response(200, json=existing_manifest)
        if request.method == "HEAD" and "/blobs/" in path:
            return httpx.Response(200)
        if request.method == "PUT" and "/manifests/" in path:
            pushed_manifest.update(json.loads(request.content.decode("utf-8")))
            return httpx.Response(201, headers={"X-DualStateHub-Materialized": "sha_sub"})
        return httpx.Response(404)

    api = DualStateApi(token="dshub_test", transport=httpx.MockTransport(handler))
    res = api.upload_folder(
        src,
        "ns/m",
        path_in_repo="sub/",
        delete_patterns="*",
    )
    assert res["sha"] == "sha_sub"
    titles = sorted(
        layer["annotations"]["org.opencontainers.image.title"]
        for layer in pushed_manifest["layers"]
    )
    # README.md outside sub/ is preserved; sub/old.bin is pruned; sub/a.bin is added.
    assert titles == ["README.md", "sub/a.bin"]
    api.close()


def test_dynamic_version_attribute() -> None:
    assert isinstance(dualstate_hub.__version__, str)
    assert dualstate_hub.__version__ == "0.4.4"
