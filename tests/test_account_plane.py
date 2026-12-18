"""Account-plane contract tests: hub tokens and organizations."""

from __future__ import annotations

import json

import httpx

from dualstate_hub.api import DualStateApi


def _api(handler, *, account_token: str | None = "dsh_account_jwt") -> DualStateApi:
    return DualStateApi(
        token="dshub_test",
        account_token=account_token,
        transport=httpx.MockTransport(handler),
    )


def test_create_hub_token_sends_scope_and_expiry_and_returns_minted_token() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/users/api-keys"
        assert request.headers["authorization"] == "Bearer dsh_account_jwt"
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            201,
            json={
                "id": 7,
                "key": "dshub_minted_secret",
                "name": "staging",
                "scope": "write",
                "grants": [],
                "expires_at": "2027-03-10T00:00:00Z",
                "allow_mcp": True,
                "allow_runtime_lease": True,
            },
        )

    api = _api(handler)
    minted = api.create_hub_token(
        "staging",
        scope="write",
        expires_in_days=30,
        allow_mcp=True,
        allow_runtime_lease=True,
    )

    assert captured["body"] == {
        "name": "staging",
        "scope": "write",
        "expires_in_days": 30,
        "allow_mcp": True,
        "allow_runtime_lease": True,
    }
    assert minted["key"] == "dshub_minted_secret"
    assert minted["id"] == 7


def test_create_hub_token_defaults_to_write_scope_and_omits_optional_fields() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(201, json={"id": 8, "key": "dshub_x", "name": "ci", "scope": "write"})

    api = _api(handler)
    api.create_hub_token("ci")

    assert captured["body"] == {"name": "ci", "scope": "write"}


def test_list_hub_tokens_uses_account_token() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(200, json=[])

    api = _api(handler)
    assert api.list_hub_tokens() == []
    assert seen == {
        "method": "GET",
        "path": "/api/users/api-keys",
        "auth": "Bearer dsh_account_jwt",
    }


def test_revoke_hub_token_uses_account_token() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(200, json={"success": True})

    api = _api(handler)
    assert api.revoke_hub_token("12") == {"success": True}
    assert seen == {
        "method": "DELETE",
        "path": "/api/users/api-keys/12",
        "auth": "Bearer dsh_account_jwt",
    }


def test_list_orgs_uses_orgs_path_and_hub_token() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(200, json=[{"slug": "dualstate-ai"}])

    api = _api(handler)
    assert api.list_orgs() == [{"slug": "dualstate-ai"}]
    assert seen == {"path": "/api/orgs", "auth": "Bearer dshub_test"}


def test_create_org_uses_orgs_path_and_account_token() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"slug": "acme", "name": "Acme"})

    api = _api(handler)
    assert api.create_org("acme", name="Acme") == {"slug": "acme", "name": "Acme"}
    assert seen == {
        "method": "POST",
        "path": "/api/orgs",
        "auth": "Bearer dsh_account_jwt",
        "body": {"slug": "acme", "name": "Acme"},
    }


def test_org_members_uses_orgs_members_path_and_hub_token() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(200, json=[{"email": "admin@example.com", "role": "owner"}])

    api = _api(handler)
    assert api.org_members("acme") == [{"email": "admin@example.com", "role": "owner"}]
    assert seen == {"path": "/api/orgs/acme/members", "auth": "Bearer dshub_test"}
