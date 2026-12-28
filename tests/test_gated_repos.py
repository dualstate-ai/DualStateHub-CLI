"""Tests for gated repositories, multi-hop resolve redirects, and content reporting."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

import dualstate_hub
from dualstate_hub import AccessRequest, AccessRequestUser, DisabledRepoError, DualStateApi
from dualstate_hub.cli import app
from dualstate_hub.errors import DualStateHubError, GatedRepoError
from dualstate_hub.models import RepoInfo

runner = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _plain(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _mock_api(handler: Any, cache_dir: Path | None = None) -> DualStateApi:
    return DualStateApi(
        token="dshub_test_secret",
        cache_dir=cache_dir,
        transport=httpx.MockTransport(handler),
    )


# ----------------------------------------------------------------------
# Public exports and RepoInfo model extensions
# ----------------------------------------------------------------------
def test_public_exports_and_repo_info_gated_fields() -> None:
    for name in ("DisabledRepoError", "AccessRequest", "AccessRequestUser"):
        assert name in dualstate_hub.__all__
        assert hasattr(dualstate_hub, name)

    info = RepoInfo.model_validate(
        {
            "id": "org/gated-model",
            "gated": "manual",
            "gatedConfig": {"heading": "Accept license"},
            "accessRequests": {"total": 12, "pending": 4, "accepted": 8},
            "accessRequestCount": 12,
            "gatedAccess": {
                "canDownload": False,
                "status": "pending",
                "rejectionReason": None,
                "requestedAt": "2026-12-28T10:00:00Z",
                "decidedAt": None,
            },
            "namespaceClaimed": False,
            "disabled": False,
        }
    )
    assert info.gated == "manual"
    assert info.gatedConfig == {"heading": "Accept license"}
    assert info.accessRequests == {"total": 12, "pending": 4, "accepted": 8}
    assert info.accessRequestCount == 12
    assert info.gatedAccess is not None
    assert info.gatedAccess["status"] == "pending"
    assert info.namespaceClaimed is False
    assert info.disabled is False


# ----------------------------------------------------------------------
# Fix 1: update_repo_settings and create_repo gated handling
# ----------------------------------------------------------------------
def test_update_repo_settings_omits_gated_unless_passed() -> None:
    payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "PUT"
        assert request.url.path == "/api/models/org/gated-model/settings"
        body = json.loads(request.content.decode("utf-8"))
        payloads.append(body)
        return httpx.Response(200, json=body)

    api = _mock_api(handler)

    # Toggling allow_anonymous_download or private must NOT send gated or xetEnabled
    api.update_repo_settings("org/gated-model", allow_anonymous_download=False)
    assert payloads[-1] == {"allowAnonymousDownload": False}
    assert "gated" not in payloads[-1]
    assert "xetEnabled" not in payloads[-1]

    api.update_repo_settings("org/gated-model", private=True)
    assert payloads[-1] == {"private": True}
    assert "gated" not in payloads[-1]

    # Explicit gated values and gated_config are forwarded verbatim
    api.update_repo_settings(
        "org/gated-model",
        gated="manual",
        gated_config={"heading": "Terms"},
    )
    assert payloads[-1] == {"gated": "manual", "gatedConfig": {"heading": "Terms"}}

    api.update_repo_settings("org/gated-model", gated="auto")
    assert payloads[-1] == {"gated": "auto"}

    api.update_repo_settings("org/gated-model", gated=False)
    assert payloads[-1] == {"gated": False}

    # gated=True and invalid values fail locally
    with pytest.raises(ValueError, match="gated must be False, 'auto', or 'manual'"):
        api.update_repo_settings("org/gated-model", gated=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="At least one setting"):
        api.update_repo_settings("org/gated-model")


def test_create_repo_gated_options() -> None:
    payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        payloads.append(body)
        return httpx.Response(200, json={"id": "org/m"})

    api = _mock_api(handler)
    api.create_repo("org/m")
    assert "gated" not in payloads[-1]
    assert "gatedConfig" not in payloads[-1]

    api.create_repo(
        "org/m",
        gated="manual",
        gated_config={"prompt": "Agree to terms"},
    )
    assert payloads[-1]["gated"] == "manual"
    assert payloads[-1]["gatedConfig"] == {"prompt": "Agree to terms"}

    with pytest.raises(ValueError, match="gated must be False, 'auto', or 'manual'"):
        api.create_repo("org/m", gated=True)  # type: ignore[arg-type]


# ----------------------------------------------------------------------
# Fix 3: ds_hub_download multi-hop same-origin vs cross-origin auth
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "objects_location",
    [
        "https://registry.dualstate.eu/objects/{oid}?repo=org/gated-model",
        "/objects/{oid}?repo=org/gated-model",
    ],
)
def test_ds_hub_download_two_hop_redirect_auth_and_sha256(
    tmp_path: Path, objects_location: str
) -> None:
    content = b"gated-lfs-weights-payload-" * 100
    oid = hashlib.sha256(content).hexdigest()
    seen: list[tuple[str, str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url), request.headers.get("authorization")))
        host = request.url.host
        path = request.url.path
        if host == "registry.dualstate.eu" and path == "/org/gated-model/resolve/main/weights.bin":
            assert request.headers.get("authorization") == "Bearer dshub_test_secret"
            if request.method == "HEAD":
                return httpx.Response(
                    302,
                    headers={
                        "Location": objects_location.format(oid=oid),
                        "X-Repo-Commit": "commit999",
                        "X-Linked-ETag": f'"{oid}"',
                        "X-Linked-Size": str(len(content)),
                    },
                )
            return httpx.Response(
                302,
                headers={"Location": objects_location.format(oid=oid)},
            )
        if host == "registry.dualstate.eu" and path == f"/objects/{oid}":
            # Same-origin hop MUST carry Authorization!
            assert request.headers.get("authorization") == "Bearer dshub_test_secret"
            return httpx.Response(
                307,
                headers={
                    "Location": (
                        "https://bucket.r2.cloudflarestorage.com/blobs/"
                        f"{oid}?X-Amz-Signature=sig123"
                    )
                },
            )
        if host == "bucket.r2.cloudflarestorage.com":
            # Cross-origin R2 hop MUST NOT receive Authorization!
            assert "authorization" not in request.headers
            return httpx.Response(200, content=content)
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path / "cache")
    downloaded = api.ds_hub_download("org/gated-model", "weights.bin")
    assert downloaded.read_bytes() == content
    assert [method for method, _, _ in seen] == ["HEAD", "GET", "GET", "GET"]
    assert seen[1][2] == "Bearer dshub_test_secret"
    assert seen[2][2] == "Bearer dshub_test_secret"
    assert seen[3][2] is None


class _FlakyByteStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes], fail_after: int | None = None) -> None:
        self._chunks = chunks
        self._fail_after = fail_after

    def __iter__(self):
        for i, chunk in enumerate(self._chunks):
            yield chunk
            if self._fail_after is not None and i == self._fail_after:
                raise httpx.RemoteProtocolError("drop mid-stream")


def test_ds_hub_download_resumes_on_r2_without_leaking_auth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("dualstate_hub.api._backoff_delay", lambda attempt, resp: 0.0)
    content = b"0123456789abcdefghijklmnopqrstuvwxyz"
    oid = hashlib.sha256(content).hexdigest()
    r2_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        path = request.url.path
        if host == "registry.dualstate.eu" and path == "/org/m/resolve/main/file.bin":
            if request.method == "HEAD":
                return httpx.Response(
                    302,
                    headers={
                        "Location": f"/objects/{oid}?repo=org/m",
                        "X-Repo-Commit": "c1",
                        "X-Linked-ETag": f'"{oid}"',
                        "X-Linked-Size": str(len(content)),
                    },
                )
            return httpx.Response(302, headers={"Location": f"/objects/{oid}?repo=org/m"})
        if host == "registry.dualstate.eu" and path == f"/objects/{oid}":
            assert request.headers.get("authorization") == "Bearer dshub_test_secret"
            return httpx.Response(
                307,
                headers={"Location": f"https://bucket.r2.cloudflarestorage.com/{oid}"},
            )
        if host == "bucket.r2.cloudflarestorage.com":
            assert "authorization" not in request.headers
            r2_calls["n"] += 1
            if r2_calls["n"] == 1:
                return httpx.Response(
                    200,
                    stream=_FlakyByteStream([content[:10], content[10:]], fail_after=0),
                )
            assert request.headers.get("range") == "bytes=10-"
            return httpx.Response(
                206,
                headers={"Content-Range": f"bytes 10-{len(content) - 1}/{len(content)}"},
                content=content[10:],
            )
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path / "cache")
    out = api.ds_hub_download("org/m", "file.bin")
    assert out.read_bytes() == content
    assert r2_calls["n"] == 2


def test_ds_hub_download_never_reattaches_auth_after_cross_origin_redirect(
    tmp_path: Path,
) -> None:
    content = b"payload"
    oid = hashlib.sha256(content).hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "registry.dualstate.eu" and "/resolve/" in request.url.path:
            if request.method == "HEAD":
                return httpx.Response(
                    200,
                    headers={
                        "X-Repo-Commit": "c1",
                        "X-Linked-ETag": f'"{oid}"',
                        "X-Linked-Size": str(len(content)),
                    },
                )
            return httpx.Response(302, headers={"Location": "https://cdn.example.net/bounce"})
        if request.url.host == "cdn.example.net":
            assert "authorization" not in request.headers
            return httpx.Response(
                307,
                headers={"Location": "https://registry.dualstate.eu/final-blob"},
            )
        if request.url.path == "/final-blob":
            assert "authorization" not in request.headers
            return httpx.Response(200, content=content)
        return httpx.Response(404)

    api = _mock_api(handler, tmp_path / "cache")
    assert api.ds_hub_download("org/m", "f.bin").read_bytes() == content


def test_ds_hub_download_redirect_loop_limit(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200, headers={"X-Repo-Commit": "c1", "Content-Length": "4"})
        return httpx.Response(302, headers={"Location": "/org/m/resolve/main/f.bin"})

    api = _mock_api(handler, tmp_path / "cache")
    with pytest.raises(DualStateHubError, match="Too many redirects"):
        api.ds_hub_download("org/m", "f.bin")


def test_ds_hub_download_surfaces_gated_and_disabled_errors(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "gated" in request.url.path:
            return httpx.Response(
                403,
                headers={
                    "X-Error-Code": "GatedRepo",
                    "X-Error-Message": "Access to model org/gated is restricted.",
                },
            )
        return httpx.Response(
            403,
            headers={
                "X-Error-Code": "DisabledRepo",
                "X-Error-Message": "Access to this resource is disabled.",
            },
        )

    api = _mock_api(handler, tmp_path / "cache")
    with pytest.raises(GatedRepoError, match="is restricted"):
        api.ds_hub_download("org/gated", "config.json")
    with pytest.raises(DisabledRepoError, match="disabled"):
        api.ds_hub_download("org/taken-down", "config.json")


# ----------------------------------------------------------------------
# Listing gated filter forwarding
# ----------------------------------------------------------------------
def test_list_models_and_datasets_gated_query_param() -> None:
    seen_queries: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_queries.append((request.url.path, request.url.params.get("gated")))
        return httpx.Response(
            200,
            json=[{"id": "ns/item", "gated": "manual"}],
            headers={"X-Total-Count": "1"},
        )

    api = _mock_api(handler)
    api.list_models(gated=True)
    api.list_models(gated=False)
    api.list_models()
    list(api.iter_models(gated=True))
    api.list_datasets(gated=True)
    list(api.iter_datasets(gated=False))

    assert seen_queries == [
        ("/api/models", "true"),
        ("/api/models", "false"),
        ("/api/models", None),
        ("/api/models", "true"),
        ("/api/datasets", "true"),
        ("/api/datasets", "false"),
    ]


# ----------------------------------------------------------------------
# Access requests and content reporting SDK methods
# ----------------------------------------------------------------------
def test_access_request_and_report_sdk_methods() -> None:
    recorded: list[tuple[str, str, dict[str, Any] | None, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        recorded.append((request.method, request.url.path, body, dict(request.url.params)))
        path = request.url.path
        if request.method == "POST" and path == "/api/models/org/m/user-access-request":
            return httpx.Response(
                200,
                json={
                    "gatedAccess": {"canDownload": False, "status": "pending"},
                    "accessRequests": {"total": 1, "pending": 1, "accepted": 0},
                },
            )
        if request.method == "DELETE" and path == "/api/models/org/m/user-access-request":
            return httpx.Response(
                200,
                json={
                    "gatedAccess": {"canDownload": False, "status": "none"},
                    "accessRequests": {"total": 0, "pending": 0, "accepted": 0},
                    "withdrawn": True,
                },
            )
        if request.method == "GET" and path == "/api/users/me/access-requests":
            return httpx.Response(
                200,
                json=[{"repo_id": "org/m", "repo_type": "model", "status": "pending"}],
            )
        if request.method == "GET" and path == "/api/datasets/org/d/user-access-request/pending":
            return httpx.Response(
                200,
                headers={"X-Total-Count": "1"},
                json=[
                    {
                        "user": {
                            "user": "bob",
                            "fullname": "Bob Researcher",
                            "email": "bob@example.org",
                        },
                        "status": "pending",
                        "timestamp": "2026-12-28T10:00:00Z",
                        "fields": {"organization": "Uni"},
                        "decidedBy": None,
                        "decidedAt": None,
                        "decisionSource": None,
                        "rejectionReason": None,
                    }
                ],
            )
        if request.method == "POST" and path == "/api/models/org/m/user-access-request/handle":
            return httpx.Response(
                200,
                json={"success": True, "user": body["user"], "status": body["status"]},
            )
        if request.method == "POST" and path == "/api/spaces/org/s/user-access-request/grant":
            return httpx.Response(
                200,
                json={"success": True, "user": body["user"], "status": "accepted"},
            )
        if request.method == "POST" and path == "/api/models/org/m/report":
            return httpx.Response(
                201,
                json={
                    "reportId": 42,
                    "status": "open",
                    "submittedAt": "2026-12-28T11:00:00Z",
                },
            )
        return httpx.Response(404)

    api = _mock_api(handler)

    res_req = api.request_access("org/m", fields={"organization": "Acme"})
    assert res_req["gatedAccess"]["status"] == "pending"
    assert recorded[-1][2] == {"acceptedTerms": True, "fields": {"organization": "Acme"}}

    res_wd = api.withdraw_access_request("org/m")
    assert res_wd["withdrawn"] is True

    mine = api.my_access_requests()
    assert mine[0]["repo_id"] == "org/m"

    reqs = api.list_access_requests(
        "org/d", repo_type="dataset", status="pending", limit=25, q="bob"
    )
    assert len(reqs) == 1
    assert isinstance(reqs[0], AccessRequest)
    assert isinstance(reqs[0].user, AccessRequestUser)
    assert reqs[0].user.user == "bob"
    assert reqs[0].user.email == "bob@example.org"
    assert recorded[-1][3] == {"limit": "25", "offset": "0", "q": "bob"}

    assert api.accept_access_request("org/m", "bob")["status"] == "accepted"
    assert recorded[-1][2] == {"user": "bob", "status": "accepted"}

    assert (
        api.reject_access_request("org/m", "bob", rejection_reason="Missing affiliation")["status"]
        == "rejected"
    )
    assert recorded[-1][2] == {
        "user": "bob",
        "status": "rejected",
        "rejectionReason": "Missing affiliation",
    }

    assert api.cancel_access_request("org/m", "bob")["status"] == "pending"
    assert recorded[-1][2] == {"user": "bob", "status": "pending"}

    assert api.grant_access("org/s", "carol", repo_type="space")["status"] == "accepted"
    assert recorded[-1][2] == {"user": "carol"}

    receipt = api.report_repo(
        "org/m",
        category="malware",
        description="Contains obfuscated pickle payload executing shell commands.",
        reporter_type="user",
        reporter_name="Alice",
        reporter_email="alice@example.org",
        reporter_organization="Security Team",
        evidence_urls=["https://example.org/scan/1"],
    )
    assert receipt["reportId"] == 42
    assert recorded[-1][2] == {
        "category": "malware",
        "description": "Contains obfuscated pickle payload executing shell commands.",
        "reporterType": "user",
        "reporterName": "Alice",
        "reporterEmail": "alice@example.org",
        "reporterOrganization": "Security Team",
        "evidenceUrls": ["https://example.org/scan/1"],
    }

    # Local validation errors
    with pytest.raises(ValueError, match="model, dataset, or space"):
        api.request_access("org/c", repo_type="container")
    with pytest.raises(ValueError, match="pending"):
        api.list_access_requests("org/m", status="unknown")
    with pytest.raises(ValueError, match="Unsupported report category"):
        api.report_repo("org/m", category="invalid_cat", description="Some valid text here")


# ----------------------------------------------------------------------
# CLI parity tests (--json, human output, and validation)
# ----------------------------------------------------------------------
class _GatedStubApi:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def __enter__(self) -> _GatedStubApi:
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def _rec(self, op: str, *args: Any, **kwargs: Any) -> None:
        self.calls.append((op, args, kwargs))

    def create_repo(self, repo_id: str, **kwargs: Any) -> dict[str, Any]:
        self._rec("create_repo", repo_id, **kwargs)
        return {"id": repo_id, "url": f"https://hub.dualstate.eu/{repo_id}"}

    def update_repo_settings(self, repo_id: str, **kwargs: Any) -> dict[str, Any]:
        self._rec("update_repo_settings", repo_id, **kwargs)
        return {"gated": kwargs.get("gated"), "private": kwargs.get("private")}

    def repo_info(self, repo_id: str, **kwargs: Any) -> RepoInfo:
        self._rec("repo_info", repo_id, **kwargs)
        return RepoInfo(
            id=repo_id,
            sha="sha123",
            private=False,
            downloads=42,
            gated="manual",
            accessRequests={"total": 7, "pending": 2, "accepted": 5},
            gatedAccess={"canDownload": False, "status": "pending"},
        )

    def list_models(self, **kwargs: Any) -> list[RepoInfo]:
        self._rec("list_models", **kwargs)
        return [RepoInfo(id="org/m", downloads=5, private=False, gated="manual")]

    def list_datasets(self, **kwargs: Any) -> list[RepoInfo]:
        self._rec("list_datasets", **kwargs)
        return [RepoInfo(id="org/d", downloads=2, private=False, gated="auto")]

    def request_access(self, repo_id: str, **kwargs: Any) -> dict[str, Any]:
        self._rec("request_access", repo_id, **kwargs)
        return {"gatedAccess": {"status": "pending", "canDownload": False}}

    def withdraw_access_request(self, repo_id: str, **kwargs: Any) -> dict[str, Any]:
        self._rec("withdraw_access_request", repo_id, **kwargs)
        return {"withdrawn": True, "gatedAccess": {"status": "none"}}

    def my_access_requests(self) -> list[dict[str, Any]]:
        self._rec("my_access_requests")
        return [
            {
                "repo_id": "org/m",
                "repo_type": "model",
                "status": "rejected",
                "rejectionReason": "Policy",
            }
        ]

    def list_access_requests(self, repo_id: str, **kwargs: Any) -> list[AccessRequest]:
        self._rec("list_access_requests", repo_id, **kwargs)
        return [
            AccessRequest(
                user=AccessRequestUser(user="bob", fullname="Bob", email="bob@example.org"),
                status=str(kwargs.get("status", "pending")),
                timestamp="2026-12-28T10:00:00Z",
                rejectionReason="Denied" if kwargs.get("status") == "rejected" else None,
            )
        ]

    def accept_access_request(self, repo_id: str, user: str, **kwargs: Any) -> dict[str, Any]:
        self._rec("accept_access_request", repo_id, user, **kwargs)
        return {"success": True, "user": user, "status": "accepted"}

    def reject_access_request(self, repo_id: str, user: str, **kwargs: Any) -> dict[str, Any]:
        self._rec("reject_access_request", repo_id, user, **kwargs)
        return {
            "success": True,
            "user": user,
            "status": "rejected",
            "rejectionReason": kwargs.get("rejection_reason"),
        }

    def cancel_access_request(self, repo_id: str, user: str, **kwargs: Any) -> dict[str, Any]:
        self._rec("cancel_access_request", repo_id, user, **kwargs)
        return {"success": True, "user": user, "status": "pending"}

    def grant_access(self, repo_id: str, user: str, **kwargs: Any) -> dict[str, Any]:
        self._rec("grant_access", repo_id, user, **kwargs)
        return {"success": True, "user": user, "status": "accepted"}

    def report_repo(self, repo_id: str, **kwargs: Any) -> dict[str, Any]:
        self._rec("report_repo", repo_id, **kwargs)
        return {"reportId": 99, "status": "open", "submittedAt": "2026-12-28T12:00:00Z"}


def test_cli_gated_create_settings_info_and_search(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _GatedStubApi()
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: stub)

    res_create = runner.invoke(app, ["repo", "create", "org/m", "--gated", "manual"])
    assert res_create.exit_code == 0
    assert stub.calls[-1][2]["gated"] == "manual"

    res_bad_create = runner.invoke(app, ["repo", "create", "org/m", "--gated", "off"])
    assert res_bad_create.exit_code != 0

    res_settings_off = runner.invoke(app, ["repo", "settings", "org/m", "--gated", "off", "--json"])
    assert res_settings_off.exit_code == 0
    assert stub.calls[-1][2]["gated"] is False
    assert json.loads(res_settings_off.stdout)["gated"] is False

    res_settings_auto = runner.invoke(app, ["repo", "settings", "org/m", "--gated", "auto"])
    assert res_settings_auto.exit_code == 0
    assert stub.calls[-1][2]["gated"] == "auto"

    res_settings_empty = runner.invoke(app, ["repo", "settings", "org/m"])
    assert res_settings_empty.exit_code != 0

    res_settings_bad = runner.invoke(app, ["repo", "settings", "org/m", "--gated", "bogus"])
    assert res_settings_bad.exit_code != 0

    res_info = runner.invoke(app, ["repo", "info", "org/m"])
    assert res_info.exit_code == 0
    assert "gated: manual" in res_info.stdout
    assert "access_requests: 7 (pending: 2)" in res_info.stdout
    assert "access_status: pending" in res_info.stdout

    res_search_m = runner.invoke(app, ["search", "models", "--gated", "--json"])
    assert res_search_m.exit_code == 0
    assert stub.calls[-1][2]["gated"] is True

    res_search_d = runner.invoke(app, ["search", "datasets", "--no-gated"])
    assert res_search_d.exit_code == 0
    assert stub.calls[-1][2]["gated"] is False

    res_search_bad = runner.invoke(app, ["search", "models", "llama", "--semantic", "--gated"])
    assert res_search_bad.exit_code != 0
    assert "--gated/--no-gated" in _plain(res_search_bad.output)


def test_cli_repo_access_and_report_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _GatedStubApi()
    monkeypatch.setattr("dualstate_hub.cli._api", lambda **kw: stub)

    # request (human + json + bad field)
    res_req = runner.invoke(
        app,
        [
            "repo",
            "access",
            "request",
            "org/m",
            "--field",
            "organization=Acme",
            "--field",
            "country=DE",
            "--accept-terms",
        ],
    )
    assert res_req.exit_code == 0
    assert "pending" in res_req.stdout
    assert stub.calls[-1][2]["fields"] == {"organization": "Acme", "country": "DE"}
    assert stub.calls[-1][2]["accepted_terms"] is True

    res_req_json = runner.invoke(
        app, ["repo", "access", "request", "org/m", "--no-accept-terms", "--json"]
    )
    assert res_req_json.exit_code == 0
    assert stub.calls[-1][2]["accepted_terms"] is False
    assert json.loads(res_req_json.stdout)["gatedAccess"]["status"] == "pending"

    res_bad_field = runner.invoke(app, ["repo", "access", "request", "org/m", "--field", "noeq"])
    assert res_bad_field.exit_code != 0

    # withdraw
    res_wd = runner.invoke(app, ["repo", "access", "withdraw", "org/m"])
    assert res_wd.exit_code == 0
    assert "Withdrew" in res_wd.stdout
    res_wd_json = runner.invoke(app, ["repo", "access", "withdraw", "org/m", "--json"])
    assert json.loads(res_wd_json.stdout)["withdrawn"] is True

    # mine
    res_mine = runner.invoke(app, ["repo", "access", "mine"])
    assert res_mine.exit_code == 0
    assert "model\torg/m\trejected\treason=Policy" in res_mine.stdout
    res_mine_json = runner.invoke(app, ["repo", "access", "mine", "--json"])
    assert json.loads(res_mine_json.stdout)[0]["repo_id"] == "org/m"

    # list
    res_list = runner.invoke(
        app,
        [
            "repo",
            "access",
            "list",
            "org/m",
            "--status",
            "rejected",
            "--limit",
            "10",
            "--query",
            "bob",
        ],
    )
    assert res_list.exit_code == 0
    assert "bob\trejected" in res_list.stdout
    assert "bob@example.org" in res_list.stdout
    assert "reason=Denied" in res_list.stdout
    assert stub.calls[-1][2]["q"] == "bob"
    assert stub.calls[-1][2]["limit"] == 10

    res_list_json = runner.invoke(app, ["repo", "access", "list", "org/m", "--json"])
    assert json.loads(res_list_json.stdout)[0]["user"]["user"] == "bob"

    res_list_bad = runner.invoke(app, ["repo", "access", "list", "org/m", "--status", "bogus"])
    assert res_list_bad.exit_code != 0

    # accept / reject / cancel / grant
    res_acc = runner.invoke(app, ["repo", "access", "accept", "org/m", "bob"])
    assert res_acc.exit_code == 0
    assert "Accepted access for bob" in res_acc.stdout
    res_acc_json = runner.invoke(app, ["repo", "access", "accept", "org/m", "bob", "--json"])
    assert json.loads(res_acc_json.stdout)["status"] == "accepted"

    res_rej = runner.invoke(
        app, ["repo", "access", "reject", "org/m", "bob", "--reason", "Incomplete form"]
    )
    assert res_rej.exit_code == 0
    assert "Rejected access for bob" in res_rej.stdout
    assert stub.calls[-1][2]["rejection_reason"] == "Incomplete form"
    res_rej_json = runner.invoke(app, ["repo", "access", "reject", "org/m", "bob", "--json"])
    assert json.loads(res_rej_json.stdout)["status"] == "rejected"

    res_can = runner.invoke(app, ["repo", "access", "cancel", "org/m", "bob"])
    assert res_can.exit_code == 0
    assert "Reset access request for bob" in res_can.stdout
    res_can_json = runner.invoke(app, ["repo", "access", "cancel", "org/m", "bob", "--json"])
    assert json.loads(res_can_json.stdout)["status"] == "pending"

    res_gr = runner.invoke(
        app, ["repo", "access", "grant", "org/m", "carol", "--repo-type", "space"]
    )
    assert res_gr.exit_code == 0
    assert "Granted access to carol" in res_gr.stdout
    assert stub.calls[-1][2]["repo_type"] == "space"
    res_gr_json = runner.invoke(app, ["repo", "access", "grant", "org/m", "carol", "--json"])
    assert json.loads(res_gr_json.stdout)["status"] == "accepted"

    # report
    res_rep = runner.invoke(
        app,
        [
            "repo",
            "report",
            "org/m",
            "--category",
            "copyright",
            "--description",
            "Unauthorized redistribution of proprietary weights.",
            "--evidence",
            "https://example.org/proof",
        ],
    )
    assert res_rep.exit_code == 0
    assert "report_id=99" in res_rep.stdout
    assert stub.calls[-1][2]["evidence_urls"] == ["https://example.org/proof"]

    res_rep_json = runner.invoke(
        app,
        [
            "repo",
            "report",
            "org/m",
            "--category",
            "other",
            "--description",
            "Detailed policy concern for review.",
            "--json",
        ],
    )
    assert res_rep_json.exit_code == 0
    assert json.loads(res_rep_json.stdout)["reportId"] == 99

    res_rep_bad = runner.invoke(
        app,
        [
            "repo",
            "report",
            "org/m",
            "--category",
            "not_a_category",
            "--description",
            "Detailed policy concern for review.",
        ],
    )
    assert res_rep_bad.exit_code != 0
