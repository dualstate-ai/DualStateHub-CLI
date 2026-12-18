"""Failure-injection and hardening tests for data integrity and transport resilience."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from dualstate_hub.api import DualStateApi
from dualstate_hub.cli import app
from dualstate_hub.errors import (
    AuthError,
    DualStateHubError,
    OfflineError,
)

runner = CliRunner()


def _mock_api(handler, cache_dir: Path | None = None) -> DualStateApi:
    return DualStateApi(
        token="dshub_test",
        cache_dir=cache_dir,
        transport=httpx.MockTransport(handler),
    )


# ----------------------------------------------------------------------
# 2.1 Manifest preservation
# ----------------------------------------------------------------------
def test_existing_manifest_layers_returns_empty_only_on_404(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "/manifests/" in request.url.path:
            return httpx.Response(
                404,
                json={"errors": [{"code": "MANIFEST_UNKNOWN", "message": "unknown"}]},
            )
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    assert api._existing_manifest_layers("ns/m", "main", None) == []


def test_existing_manifest_layers_propagates_500(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "/manifests/" in request.url.path:
            return httpx.Response(500, json={"error": "internal"})
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    api.http.max_retries = 0
    with pytest.raises(DualStateHubError):
        api._existing_manifest_layers("ns/m", "main", None)


def test_existing_manifest_layers_propagates_401(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "/manifests/" in request.url.path:
            return httpx.Response(401, json={"error": "unauthorized"})
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    with pytest.raises(AuthError):
        api._existing_manifest_layers("ns/m", "main", None)


# ----------------------------------------------------------------------
# 2.2 Resumable downloads
# ----------------------------------------------------------------------
def test_download_blob_resumes_with_206(tmp_path: Path) -> None:
    content = b"abcdefghijklmnopqrstuvwxyz"
    digest = f"sha256:{hashlib.sha256(content).hexdigest()}"
    dest = tmp_path / "blob.bin"
    offset = 5
    (dest.with_name(dest.name + ".incomplete")).write_bytes(content[:offset])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "oci.dualstate.eu" and "/blobs/" in request.url.path:
            return httpx.Response(307, headers={"Location": "https://cdn.dualstate.eu/presigned/x"})
        if request.url.host == "cdn.dualstate.eu":
            assert request.headers.get("range") == f"bytes={offset}-"
            return httpx.Response(
                206,
                headers={"Content-Range": f"bytes {offset}-{len(content) - 1}/{len(content)}"},
                content=content[offset:],
            )
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    api.oci.download_blob("ns/m", digest, dest, None, expected_size=len(content))
    assert dest.read_bytes() == content
    assert not dest.with_name(dest.name + ".incomplete").exists()


def test_download_blob_falls_back_to_200(tmp_path: Path) -> None:
    content = b"abcdefghijklmnopqrstuvwxyz"
    digest = f"sha256:{hashlib.sha256(content).hexdigest()}"
    dest = tmp_path / "blob.bin"
    (dest.with_name(dest.name + ".incomplete")).write_bytes(b"partial-garbage")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "oci.dualstate.eu" and "/blobs/" in request.url.path:
            return httpx.Response(307, headers={"Location": "https://cdn.dualstate.eu/presigned/x"})
        if request.url.host == "cdn.dualstate.eu":
            return httpx.Response(200, content=content)
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    api.oci.download_blob("ns/m", digest, dest, None, expected_size=len(content))
    assert dest.read_bytes() == content


def test_download_blob_416_promotes_complete(tmp_path: Path) -> None:
    content = b"complete-content"
    digest = f"sha256:{hashlib.sha256(content).hexdigest()}"
    dest = tmp_path / "blob.bin"
    (dest.with_name(dest.name + ".incomplete")).write_bytes(content)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "oci.dualstate.eu" and "/blobs/" in request.url.path:
            return httpx.Response(416)
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    api.oci.download_blob("ns/m", digest, dest, None, expected_size=len(content))
    assert dest.read_bytes() == content


def test_download_blob_digest_mismatch(tmp_path: Path) -> None:
    digest = f"sha256:{hashlib.sha256(b'expected').hexdigest()}"
    dest = tmp_path / "blob.bin"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "oci.dualstate.eu" and "/blobs/" in request.url.path:
            return httpx.Response(307, headers={"Location": "https://cdn.dualstate.eu/presigned/x"})
        if request.url.host == "cdn.dualstate.eu":
            return httpx.Response(200, content=b"corrupted")
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    with pytest.raises(DualStateHubError):
        api.oci.download_blob("ns/m", digest, dest, None)


# ----------------------------------------------------------------------
# 3.1 Retry policy
# ----------------------------------------------------------------------
def test_request_retries_5xx(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("dualstate_hub.http._backoff_delay", lambda attempt, response: 0.0)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(200, json={"id": "ns/ok"})

    api = _mock_api(handler, tmp_path)
    api.http.max_retries = 3
    info = api.repo_info("ns/ok")
    assert info.id == "ns/ok"
    assert calls["n"] == 3


def test_request_retries_transport_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("dualstate_hub.http._backoff_delay", lambda attempt, response: 0.0)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json={"id": "ns/ok"})

    api = _mock_api(handler, tmp_path)
    api.http.max_retries = 2
    info = api.repo_info("ns/ok")
    assert info.id == "ns/ok"
    assert calls["n"] == 2


# ----------------------------------------------------------------------
# 2.3 / 3.4 Concurrent cache writes
# ----------------------------------------------------------------------
def test_concurrent_blob_downloads_no_corruption(tmp_path: Path) -> None:
    content = b"x" * 64 * 1024
    digest = f"sha256:{hashlib.sha256(content).hexdigest()}"
    dest = tmp_path / "blob.bin"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "oci.dualstate.eu" and "/blobs/" in request.url.path:
            return httpx.Response(307, headers={"Location": "https://cdn.dualstate.eu/presigned/x"})
        if request.url.host == "cdn.dualstate.eu":
            return httpx.Response(200, content=content)
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda _: api.oci.download_blob("ns/m", digest, dest, None), range(8)))

    assert dest.read_bytes() == content
    assert not dest.with_name(dest.name + ".incomplete").exists()


# ----------------------------------------------------------------------
# 3.2 Chunked upload 416 recovery
# ----------------------------------------------------------------------
def test_upload_blob_recovers_from_416(tmp_path: Path) -> None:
    blob = b"abcdef"
    digest = f"sha256:{hashlib.sha256(blob).hexdigest()}"
    file_path = tmp_path / "data.bin"
    file_path.write_bytes(blob)

    state = {"server_offset": 3, "chunks": [], "get_called": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.method
        path = request.url.path
        if request.url.host != "oci.dualstate.eu":
            return httpx.Response(404)
        if method == "HEAD" and "/blobs/" in path:
            return httpx.Response(404)
        if method == "POST" and path.endswith("/blobs/uploads/"):
            return httpx.Response(202, headers={"Location": "/v2/ns/m/blobs/uploads/u1"})
        if method == "GET" and "/blobs/uploads/" in path:
            state["get_called"] += 1
            return httpx.Response(204, headers={"Range": f"0-{state['server_offset'] - 1}"})
        if method == "PATCH" and "/blobs/uploads/" in path:
            start = int(request.headers["content-range"].split("-")[0])
            if start != state["server_offset"]:
                return httpx.Response(
                    416, json={"errors": [{"code": "RANGE_INVALID", "message": "offset"}]}
                )
            state["chunks"].append(request.content)
            state["server_offset"] += len(request.content)
            return httpx.Response(202, headers={"Location": "/v2/ns/m/blobs/uploads/u1"})
        if method == "PUT" and "/blobs/uploads/" in path:
            return httpx.Response(201)
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    got_digest, _ = api.oci.upload_blob_file("ns/m", file_path, None)
    assert got_digest == digest
    assert state["get_called"] == 1
    assert b"".join(state["chunks"]) == blob[3:]


# ----------------------------------------------------------------------
# 3.3 Bearer token 401 refresh
# ----------------------------------------------------------------------
def test_bearer_token_refreshes_on_401(tmp_path: Path) -> None:
    tokens = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/":
            return httpx.Response(
                401,
                headers={
                    "WWW-Authenticate": (
                        'Bearer realm="https://oci.dualstate.eu/token",service="x"'
                    )
                },
            )
        if path == "/token":
            tokens["n"] += 1
            return httpx.Response(200, json={"token": f"tok{tokens['n']}", "expires_in": 300})
        if path == "/v2/ns/m/manifests/main":
            auth = request.headers.get("authorization")
            if auth == "Bearer tok1":
                return httpx.Response(401, json={"errors": [{"code": "UNAUTHORIZED"}]})
            if auth == "Bearer tok2":
                return httpx.Response(200, json={"schemaVersion": 2, "layers": []})
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    bearer = api.oci.get_bearer_token("ns/m", "pull")
    assert bearer == "tok1"
    manifest = api.oci.fetch_manifest("ns/m", "main", bearer)
    assert manifest["layers"] == []
    assert tokens["n"] == 2


# ----------------------------------------------------------------------
# 3.5 Paginated listing
# ----------------------------------------------------------------------
def test_list_models_paginate(tmp_path: Path) -> None:
    total = 5

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/models":
            offset = int(request.url.params["offset"])
            limit = int(request.url.params["limit"])
            items = [
                {"id": f"ns/m{i}", "private": False}
                for i in range(offset, min(offset + limit, total))
            ]
            return httpx.Response(200, json=items, headers={"X-Total-Count": str(total)})
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    items = api.list_models(paginate=True, limit=2)
    assert [i.id for i in items] == ["ns/m0", "ns/m1", "ns/m2", "ns/m3", "ns/m4"]


# ----------------------------------------------------------------------
# 4.1 Per-call local_files_only
# ----------------------------------------------------------------------
def test_local_files_only_never_touches_network(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("network must not be used while local_files_only")

    api = _mock_api(handler, tmp_path)
    with pytest.raises(OfflineError):
        api.ds_hub_download("ns/m", "f.bin", local_files_only=True)


# ----------------------------------------------------------------------
# 4.3 / 4.4 CLI confirmation and parity
# ----------------------------------------------------------------------
def test_cli_repo_delete_requires_confirmation() -> None:
    res = runner.invoke(app, ["repo", "delete", "ns/m"])
    assert res.exit_code != 0


def test_cli_cache_delete_dry_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DS_CACHE_DIR", str(tmp_path / "cache"))
    res = runner.invoke(app, ["cache", "delete-cache", "--dry-run", "--json"])
    assert res.exit_code == 0
    data = json.loads(res.stdout)
    assert data["dry_run"] is True


class _FakeApi:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __enter__(self) -> _FakeApi:
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def update_repo_settings(self, repo_id: str, **kwargs: object) -> dict:
        self.calls.append(("settings", repo_id, kwargs))
        return {"private": kwargs.get("private"), "gated": False}

    def delete_tag(self, repo_id: str, tag: str, **kwargs: object) -> dict:
        self.calls.append(("delete-tag", repo_id, tag))
        return {"deleted": True, "tag": tag}

    def delete_branch(self, repo_id: str, branch: str, **kwargs: object) -> dict:
        self.calls.append(("delete-branch", repo_id, branch))
        return {"deleted": True, "branch": branch}


def test_cli_repo_parity_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeApi()
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: fake)

    res = runner.invoke(app, ["repo", "settings", "ns/m", "--private", "--json"])
    assert res.exit_code == 0
    assert fake.calls[0][0] == "settings"
    assert fake.calls[0][2]["private"] is True

    res = runner.invoke(app, ["repo", "delete-tag", "ns/m", "v1", "--yes", "--json"])
    assert res.exit_code == 0
    assert json.loads(res.stdout)["deleted"] is True

    res = runner.invoke(app, ["repo", "delete-branch", "ns/m", "dev", "--yes", "--json"])
    assert res.exit_code == 0
    assert json.loads(res.stdout)["deleted"] is True


# ----------------------------------------------------------------------
# Security, cache hygiene, and resilience regressions
# ----------------------------------------------------------------------
def test_snapshot_download_rejects_path_traversal(tmp_path: Path) -> None:
    content = b"evil"
    digest = f"sha256:{hashlib.sha256(content).hexdigest()}"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/models/ns/m/revision/main":
            return httpx.Response(200, json={"id": "ns/m", "sha": "abc123"})
        if request.url.path == "/v2/":
            return httpx.Response(200)
        if request.url.path == "/token":
            return httpx.Response(200, json={"token": "tok"})
        if request.url.path == "/v2/ns/m/manifests/main":
            return httpx.Response(
                200,
                json={
                    "schemaVersion": 2,
                    "layers": [
                        {
                            "digest": digest,
                            "size": len(content),
                            "annotations": {"org.opencontainers.image.title": "../../escape.txt"},
                        }
                    ],
                },
            )
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path / "cache")
    with pytest.raises(DualStateHubError, match="Unsafe path traversal"):
        api.snapshot_download("ns/m", local_dir=tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_ds_hub_download_rejects_path_traversal(tmp_path: Path) -> None:
    api = _mock_api(lambda req: httpx.Response(404), tmp_path / "cache")
    with pytest.raises(DualStateHubError, match="Unsafe path traversal"):
        api.ds_hub_download("ns/m", "../secret.txt", local_files_only=True)


def test_force_download_redownloads_cached_blob(tmp_path: Path) -> None:
    content = b"fresh-bytes"
    digest = f"sha256:{hashlib.sha256(content).hexdigest()}"
    blob_downloads = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/models/ns/m/revision/main":
            return httpx.Response(200, json={"id": "ns/m", "sha": "commit1"})
        if request.url.path == "/v2/":
            return httpx.Response(200)
        if request.url.path == "/token":
            return httpx.Response(200, json={"token": "tok"})
        if request.url.path == "/v2/ns/m/manifests/main":
            return httpx.Response(
                200,
                json={
                    "schemaVersion": 2,
                    "layers": [
                        {
                            "digest": digest,
                            "size": len(content),
                            "annotations": {"org.opencontainers.image.title": "a.bin"},
                        }
                    ],
                },
            )
        if request.url.host == "oci.dualstate.eu" and "/blobs/" in request.url.path:
            return httpx.Response(307, headers={"Location": "https://cdn.dualstate.eu/b"})
        if request.url.host == "cdn.dualstate.eu":
            blob_downloads["n"] += 1
            return httpx.Response(200, content=content)
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path / "cache")
    api.snapshot_download("ns/m")
    assert blob_downloads["n"] == 1
    api.snapshot_download("ns/m")
    assert blob_downloads["n"] == 1
    api.snapshot_download("ns/m", force_download=True)
    assert blob_downloads["n"] == 2


def test_failed_snapshot_does_not_write_ref(tmp_path: Path) -> None:
    content = b"ok"
    digest = f"sha256:{hashlib.sha256(content).hexdigest()}"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/models/ns/m/revision/main":
            return httpx.Response(200, json={"id": "ns/m", "sha": "commit_fail"})
        if request.url.path == "/v2/":
            return httpx.Response(200)
        if request.url.path == "/token":
            return httpx.Response(200, json={"token": "tok"})
        if request.url.path == "/v2/ns/m/manifests/main":
            return httpx.Response(
                200,
                json={
                    "schemaVersion": 2,
                    "layers": [
                        {
                            "digest": digest,
                            "size": len(content),
                            "annotations": {"org.opencontainers.image.title": "a.bin"},
                        }
                    ],
                },
            )
        if "/blobs/" in request.url.path:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path / "cache")
    api.http.max_retries = 0
    with pytest.raises(DualStateHubError):
        api.snapshot_download("ns/m")

    with pytest.raises(OfflineError):
        api.snapshot_download("ns/m", local_files_only=True)


def test_persistent_416_fails_instead_of_infinite_loop(tmp_path: Path) -> None:
    digest = f"sha256:{hashlib.sha256(b'abc').hexdigest()}"
    dest = tmp_path / "blob.bin"

    def handler(request: httpx.Request) -> httpx.Response:
        if "/blobs/" in request.url.path:
            return httpx.Response(416)
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    with pytest.raises(DualStateHubError, match="HTTP 416"):
        api.oci.download_blob("ns/m", digest, dest, None, expected_size=3)


class _FlakyByteStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes], fail_after: int | None = None) -> None:
        self._chunks = chunks
        self._fail_after = fail_after

    def __iter__(self):
        for i, chunk in enumerate(self._chunks):
            yield chunk
            if self._fail_after is not None and i == self._fail_after:
                raise httpx.RemoteProtocolError("connection dropped mid-stream")


def test_mid_stream_disconnect_resumes_via_range(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("dualstate_hub.oci._backoff_delay", lambda attempt, resp: 0.0)
    content = b"0123456789abcdefghij"
    digest = f"sha256:{hashlib.sha256(content).hexdigest()}"
    dest = tmp_path / "blob.bin"
    cdn_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "oci.dualstate.eu" and "/blobs/" in request.url.path:
            return httpx.Response(307, headers={"Location": "https://cdn.dualstate.eu/b"})
        if request.url.host == "cdn.dualstate.eu":
            cdn_calls["n"] += 1
            if cdn_calls["n"] == 1:
                return httpx.Response(
                    200,
                    stream=_FlakyByteStream([content[:8], content[8:]], fail_after=0),
                )
            assert request.headers.get("range") == "bytes=8-"
            return httpx.Response(
                206,
                headers={"Content-Range": f"bytes 8-{len(content) - 1}/{len(content)}"},
                content=content[8:],
            )
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    api.oci.download_blob("ns/m", digest, dest, None, expected_size=len(content))
    assert dest.read_bytes() == content
    assert cdn_calls["n"] == 2


def test_bearer_refresh_propagates_to_subsequent_calls(tmp_path: Path) -> None:
    token_exchanges = {"n": 0}
    manifest_auths: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/":
            return httpx.Response(
                401,
                headers={
                    "WWW-Authenticate": 'Bearer realm="https://oci.dualstate.eu/token",service="x"'
                },
            )
        if path == "/token":
            token_exchanges["n"] += 1
            return httpx.Response(
                200, json={"token": f"tok{token_exchanges['n']}", "expires_in": 300}
            )
        if path == "/v2/ns/m/manifests/main":
            auth = request.headers.get("authorization")
            manifest_auths.append(auth)
            if auth == "Bearer tok1":
                return httpx.Response(401, json={"errors": [{"code": "UNAUTHORIZED"}]})
            return httpx.Response(200, json={"schemaVersion": 2, "layers": []})
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    stale_bearer = api.oci.get_bearer_token("ns/m", "pull")
    assert stale_bearer == "tok1"
    # First call hits 401 and refreshes cache to tok2.
    api.oci.fetch_manifest("ns/m", "main", stale_bearer)
    # Second call still passing stale_bearer should reuse cached tok2 directly without 401.
    api.oci.fetch_manifest("ns/m", "main", stale_bearer)
    assert token_exchanges["n"] == 2
    assert manifest_auths == ["Bearer tok1", "Bearer tok2", "Bearer tok2"]


def test_upload_blob_416_recovers_when_server_has_all_bytes(tmp_path: Path) -> None:
    blob = b"abcdef"
    digest = f"sha256:{hashlib.sha256(blob).hexdigest()}"
    file_path = tmp_path / "data.bin"
    file_path.write_bytes(blob)
    put_called = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.method
        path = request.url.path
        if method == "HEAD" and "/blobs/" in path:
            return httpx.Response(404)
        if method == "POST" and path.endswith("/blobs/uploads/"):
            return httpx.Response(202, headers={"Location": "/v2/ns/m/blobs/uploads/u1"})
        if method == "PATCH" and "/blobs/uploads/" in path:
            return httpx.Response(416, json={"errors": [{"code": "RANGE_INVALID"}]})
        if method == "GET" and "/blobs/uploads/" in path:
            return httpx.Response(204, headers={"Range": f"0-{len(blob) - 1}"})
        if method == "PUT" and "/blobs/uploads/" in path:
            put_called["n"] += 1
            return httpx.Response(201)
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path)
    got_digest, size = api.oci.upload_blob_file("ns/m", file_path, None)
    assert got_digest == digest
    assert size == len(blob)
    assert put_called["n"] == 1


def test_upload_folder_delete_patterns_prunes_removed_files(tmp_path: Path) -> None:
    src = tmp_path / "folder"
    src.mkdir()
    (src / "keep.txt").write_bytes(b"new-keep")

    manifests: dict[str, dict] = {
        "main": {
            "schemaVersion": 2,
            "layers": [
                {
                    "mediaType": "application/octet-stream",
                    "digest": f"sha256:{hashlib.sha256(b'old').hexdigest()}",
                    "size": 3,
                    "annotations": {"org.opencontainers.image.title": "stale.txt"},
                },
                {
                    "mediaType": "application/octet-stream",
                    "digest": f"sha256:{hashlib.sha256(b'old-keep').hexdigest()}",
                    "size": 8,
                    "annotations": {"org.opencontainers.image.title": "keep.txt"},
                },
            ],
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/":
            return httpx.Response(200)
        if path == "/token":
            return httpx.Response(200, json={"token": "tok"})
        if request.method == "GET" and "/manifests/" in path:
            return httpx.Response(200, json=manifests["main"])
        if request.method == "HEAD" and "/blobs/" in path:
            return httpx.Response(200)
        if request.method == "PUT" and "/manifests/" in path:
            manifests["main"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(201, headers={"X-DualStateHub-Materialized": "newsha"})
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path / "cache")
    api.upload_folder(src, "ns/m", delete_patterns="*")
    titles = [
        layer["annotations"]["org.opencontainers.image.title"]
        for layer in manifests["main"]["layers"]
    ]
    assert titles == ["keep.txt"]


def test_resolve_non_lfs_dedups_blob_by_sha256(tmp_path: Path) -> None:
    content = b"small-non-lfs-readme"
    sha256_hex = hashlib.sha256(content).hexdigest()
    git_sha1 = "a" * 40

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ns/m/resolve/main/README.md":
            if request.method == "HEAD":
                return httpx.Response(
                    200,
                    headers={
                        "X-Repo-Commit": "commit42",
                        "ETag": f'"{git_sha1}"',
                        "Content-Length": str(len(content)),
                    },
                )
            if request.method == "GET":
                return httpx.Response(200, content=content)
        return httpx.Response(404)

    cache_dir = tmp_path / "cache"
    api = _mock_api(handler, cache_dir)
    out = api.ds_hub_download("ns/m", "README.md")
    assert out.read_bytes() == content
    repo_dir = cache_dir / "hub" / "models--ns--m"
    expected_blob = repo_dir / "blobs" / sha256_hex[:2] / sha256_hex[2:]
    assert expected_blob.is_file()
    # No duplicate blob left under the git sha1 key, and no .lock files in cache.
    all_blobs = [p for p in (repo_dir / "blobs").rglob("*") if p.is_file()]
    assert all_blobs == [expected_blob]
    assert not list(repo_dir.rglob("*.lock"))


def test_cli_cache_delete_dry_run_honors_pattern(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache_dir = tmp_path / "cache"
    for repo_folder, payload in [("models--ns--keep", b"1234"), ("models--ns--drop", b"12345678")]:
        blob = cache_dir / "hub" / repo_folder / "blobs" / "ab" / "cdef"
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(payload)

    monkeypatch.setenv("DS_CACHE_DIR", str(cache_dir))
    res = runner.invoke(
        app, ["cache", "delete-cache", "--dry-run", "--pattern", "ns/drop", "--json"]
    )
    assert res.exit_code == 0
    data = json.loads(res.stdout)
    assert data["dry_run"] is True
    assert data["pattern"] == "ns/drop"
    assert [r["repo_id"] for r in data["repos"]] == ["ns/drop"]
    assert data["reclaimable_size"] == 8
