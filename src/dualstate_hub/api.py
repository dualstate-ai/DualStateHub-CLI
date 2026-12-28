"""High-level DualStateApi client and convenience functions."""

from __future__ import annotations

import fnmatch
import hashlib
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, BinaryIO, Literal, cast
from urllib.parse import urljoin, urlparse

import httpx
from tqdm import tqdm

from dualstate_hub._version import __version__
from dualstate_hub.auth import delete_token, get_token, save_token
from dualstate_hub.cache import (
    blob_path_for_oid,
    link_or_copy_blob,
    locked,
    normalize_oid,
    read_ref,
    repo_cache_dir,
    safe_join,
    write_ref,
)
from dualstate_hub.checkpoint import (
    collect_checkpoint_files,
    default_label_prefix,
    format_label,
    next_label_with_prefix,
    stage_checkpoint_upload,
    validate_kind,
    validate_label,
)
from dualstate_hub.config import HubConfig, load_config
from dualstate_hub.errors import (
    CheckpointManifestError,
    ConflictError,
    DualStateHubError,
    EntryNotFoundError,
    OfflineError,
    RepositoryNotFoundError,
    TrainingRunNotFound,
    ValidationError,
    raise_for_status,
)
from dualstate_hub.http import HttpClient, _backoff_delay, _is_transient_error
from dualstate_hub.models import (
    AccessRequest,
    CheckpointUpload,
    RepoFile,
    RepoInfo,
    RepoRef,
    RepoRefs,
    TrainingRun,
    TrainingRunMember,
)
from dualstate_hub.oci import (
    OciClient,
    _verify_content_range,
    oci_repo_name,
    sha256_file,
)

_REPO_TYPE_PLURAL = {
    "model": "models",
    "dataset": "datasets",
    "space": "spaces",
    "container": "containers",
    "checkpoint": "checkpoints",
}

_GATED_PLURAL_TYPES = frozenset({"models", "datasets", "spaces"})
_ACCESS_REQUEST_STATUSES = frozenset({"pending", "accepted", "rejected"})
_MAX_RESOLVE_REDIRECTS = 5

REPORT_CATEGORIES = (
    "cbrn",
    "copyright",
    "illegal_content",
    "malware",
    "privacy_pii",
    "harassment_csam",
    "license_violation",
    "authority_order",
    "other",
)


def _plural_type(repo_type: str) -> str:
    if repo_type in _REPO_TYPE_PLURAL:
        return _REPO_TYPE_PLURAL[repo_type]
    if repo_type in _REPO_TYPE_PLURAL.values():
        return repo_type
    raise ValueError(f"Unsupported repo_type: {repo_type}")


def _gated_plural_type(repo_type: str) -> str:
    plural = _plural_type(repo_type)
    if plural not in _GATED_PLURAL_TYPES:
        raise ValueError(
            f"Gated access endpoints only support model, dataset, or space repos, got: {repo_type}"
        )
    return plural


def _validate_gated_mode(gated: object) -> Literal[False, "auto", "manual"]:
    if gated is False:
        return False
    if gated == "auto":
        return "auto"
    if gated == "manual":
        return "manual"
    raise ValueError("gated must be False, 'auto', or 'manual'")


def _url_origin(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if scheme == "https" else 80 if scheme == "http" else 0)
    return scheme, host, port


def _split_repo_id(repo_id: str) -> tuple[str | None, str]:
    cleaned = repo_id.strip("/")
    if "/" in cleaned:
        org, name = cleaned.split("/", 1)
        return org, name
    return None, cleaned


def _translate_run_not_found(exc: RepositoryNotFoundError) -> RepositoryNotFoundError:
    if isinstance(exc, TrainingRunNotFound) or "training run" in str(exc).lower():
        return TrainingRunNotFound(str(exc), status_code=exc.status_code, response=exc.response)
    return exc


def _matches_patterns(
    path: str,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
) -> bool:
    if allow_patterns:
        if not any(fnmatch.fnmatch(path, pat) for pat in allow_patterns):
            return False
    if ignore_patterns:
        if any(fnmatch.fnmatch(path, pat) for pat in ignore_patterns):
            return False
    return True


def _run_concurrently(
    items: list[Any],
    worker: Callable[[Any], tuple[Any, int]],
    *,
    max_workers: int,
    total_bytes: int | None,
    desc: str,
    show_progress: bool | None,
) -> list[Any]:
    """Run worker over items, coordinating progress and returning results in order."""
    disabled = (not show_progress) if show_progress is not None else (not os.isatty(1))
    show_bar = total_bytes is not None and not disabled
    lock = threading.Lock()
    pbar = (
        tqdm(total=total_bytes, unit="B", unit_scale=True, desc=desc, disable=not show_bar)
        if show_bar
        else None
    )

    results: dict[int, Any] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        future_to_index = {ex.submit(worker, item): i for i, item in enumerate(items)}
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            value, size = future.result()
            results[index] = value
            if pbar is not None:
                with lock:
                    pbar.update(size)

    if pbar is not None:
        pbar.close()
    return [results[i] for i in range(len(items))]


class DualStateApi:
    """Python client for the DualState Hub registry, account, and OCI planes."""

    def __init__(
        self,
        *,
        token: str | None = None,
        endpoint: str | None = None,
        oci_endpoint: str | None = None,
        hub_endpoint: str | None = None,
        account_token: str | None = None,
        home_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        offline: bool | None = None,
        transport: httpx.BaseTransport | None = None,
        warning_handler: Callable[[str], None] | None = None,
    ) -> None:
        self.config: HubConfig = load_config(
            endpoint=endpoint,
            oci_endpoint=oci_endpoint,
            hub_endpoint=hub_endpoint,
            home_dir=home_dir,
            cache_dir=cache_dir,
            offline=offline,
        )
        self.token: str | None = get_token(token, config=self.config)
        raw_account_token = account_token or os.environ.get("DS_HUB_ACCOUNT_TOKEN")
        self.account_token: str | None = raw_account_token.strip() if raw_account_token else None
        self.http = HttpClient(
            token=self.token,
            offline=self.config.offline,
            transport=transport,
            warning_handler=warning_handler,
        )
        self.oci = OciClient(self.http, self.config.oci_endpoint)

    def close(self) -> None:
        self.http.close()

    def __enter__(self) -> DualStateApi:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------
    def whoami(self) -> dict[str, Any]:
        """Return the authenticated user/token identity from /api/whoami-v2."""
        resp = self.http.request("GET", f"{self.config.endpoint}/api/whoami-v2")
        return cast(dict[str, Any], resp.json())

    # ------------------------------------------------------------------
    # Repositories
    # ------------------------------------------------------------------
    def create_repo(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
        private: bool | None = None,
        exist_ok: bool = False,
        run_id: str | None = None,
        gated: Literal[False, "auto", "manual"] | None = None,
        gated_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a model, dataset, space, container, or checkpoint repository."""
        if run_id is not None and repo_type != "checkpoint":
            raise ValueError("run_id is only valid for checkpoint repositories")
        organization, name = _split_repo_id(repo_id)
        payload: dict[str, Any] = {
            "type": repo_type,
            "name": name,
            "exists_ok": exist_ok,
        }
        if organization is not None:
            payload["organization"] = organization
        if private is not None:
            payload["private"] = private
        if run_id is not None:
            payload["run_id"] = run_id
        if gated is not None:
            payload["gated"] = _validate_gated_mode(gated)
        if gated_config is not None:
            payload["gatedConfig"] = gated_config
        resp = self.http.request(
            "POST",
            f"{self.config.endpoint}/api/repos/create",
            json=payload,
        )
        return cast(dict[str, Any], resp.json())

    def create_checkpoint_repo(
        self,
        repo_id: str,
        *,
        run_id: str,
        private: bool | None = True,
        exist_ok: bool = False,
    ) -> dict[str, Any]:
        """Create (or adopt with ``exist_ok``) a checkpoint repo attached to a run."""
        return self.create_repo(
            repo_id,
            repo_type="checkpoint",
            private=private,
            exist_ok=exist_ok,
            run_id=run_id,
        )

    def delete_repo(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
    ) -> dict[str, Any]:
        """Delete a repository."""
        organization, name = _split_repo_id(repo_id)
        payload: dict[str, Any] = {"type": repo_type, "name": name}
        if organization is not None:
            payload["organization"] = organization
        resp = self.http.request(
            "DELETE",
            f"{self.config.endpoint}/api/repos/delete",
            json=payload,
        )
        return resp.json() if resp.content else {"deleted": True, "repo_id": repo_id}

    def repo_info(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
        revision: str | None = None,
    ) -> RepoInfo:
        """Fetch repository metadata, optionally at a specific revision."""
        plural = _plural_type(repo_type)
        if revision:
            url = f"{self.config.endpoint}/api/{plural}/{repo_id}/revision/{revision}"
        else:
            url = f"{self.config.endpoint}/api/{plural}/{repo_id}"
        resp = self.http.request("GET", url)
        return RepoInfo.model_validate(resp.json())

    def repo_metadata(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
        revision: str | None = None,
    ) -> dict[str, Any]:
        """Fetch derived repository metadata, provenance, and security details."""
        plural = _plural_type(repo_type)
        params = {"revision": revision} if revision else None
        resp = self.http.request(
            "GET",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/metadata",
            params=params,
        )
        return cast(dict[str, Any], resp.json())

    def update_repo_settings(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
        private: bool | None = None,
        allow_anonymous_download: bool | None = None,
        gated: Literal[False, "auto", "manual"] | None = None,
        gated_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Update repository visibility, gating, and anonymous-download settings."""
        plural = _plural_type(repo_type)
        payload: dict[str, Any] = {}
        if private is not None:
            payload["private"] = private
        if allow_anonymous_download is not None:
            payload["allowAnonymousDownload"] = allow_anonymous_download
        if gated is not None:
            payload["gated"] = _validate_gated_mode(gated)
        if gated_config is not None:
            payload["gatedConfig"] = gated_config
        if not payload:
            raise ValueError(
                "At least one setting (private, allow_anonymous_download, gated, or "
                "gated_config) must be provided."
            )
        resp = self.http.request(
            "PUT",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/settings",
            json=payload,
        )
        return resp.json() if resp.content else payload

    def update_repo_card(
        self,
        repo_id: str,
        card_data: dict[str, Any],
        *,
        repo_type: str = "model",
    ) -> dict[str, Any]:
        """Update README frontmatter via PUT /api/{type}/{id}/card."""
        plural = _plural_type(repo_type)
        resp = self.http.request(
            "PUT",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/card",
            json={"cardData": card_data},
        )
        return resp.json() if resp.content else {"cardData": card_data}

    def repo_readme(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
        revision: str = "main",
    ) -> str:
        """Fetch the plain-text README for a repository revision."""
        plural = _plural_type(repo_type)
        resp = self.http.request(
            "GET",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/readme/{revision}",
        )
        return resp.text

    # ------------------------------------------------------------------
    # Gated access requests & content reporting
    # ------------------------------------------------------------------
    def request_access(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
        accepted_terms: bool = True,
        fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Submit an access request for a gated repository."""
        plural = _gated_plural_type(repo_type)
        payload: dict[str, Any] = {"acceptedTerms": accepted_terms}
        if fields is not None:
            payload["fields"] = fields
        resp = self.http.request(
            "POST",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/user-access-request",
            json=payload,
        )
        return cast(dict[str, Any], resp.json())

    def withdraw_access_request(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
    ) -> dict[str, Any]:
        """Withdraw the caller's pending access request for a gated repository."""
        plural = _gated_plural_type(repo_type)
        resp = self.http.request(
            "DELETE",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/user-access-request",
        )
        return cast(dict[str, Any], resp.json())

    def my_access_requests(self) -> list[dict[str, Any]]:
        """List the authenticated user's own gated access requests."""
        resp = self.http.request(
            "GET",
            f"{self.config.endpoint}/api/users/me/access-requests",
        )
        return cast(list[dict[str, Any]], resp.json())

    def list_access_requests(
        self,
        repo_id: str,
        *,
        status: str = "pending",
        repo_type: str = "model",
        limit: int = 50,
        offset: int = 0,
        q: str | None = None,
    ) -> list[AccessRequest]:
        """List gated access requests for a repository (requires governance role)."""
        if status not in _ACCESS_REQUEST_STATUSES:
            raise ValueError("status must be 'pending', 'accepted', or 'rejected'")
        plural = _gated_plural_type(repo_type)
        params: dict[str, Any] = {"limit": min(limit, 500), "offset": offset}
        if q:
            params["q"] = q
        resp = self.http.request(
            "GET",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/user-access-request/{status}",
            params=params,
        )
        return [AccessRequest.model_validate(item) for item in resp.json()]

    def accept_access_request(
        self,
        repo_id: str,
        user: str,
        *,
        repo_type: str = "model",
    ) -> dict[str, Any]:
        """Accept a user's access request for a gated repository."""
        plural = _gated_plural_type(repo_type)
        resp = self.http.request(
            "POST",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/user-access-request/handle",
            json={"user": user, "status": "accepted"},
        )
        return cast(dict[str, Any], resp.json())

    def reject_access_request(
        self,
        repo_id: str,
        user: str,
        *,
        repo_type: str = "model",
        rejection_reason: str | None = None,
    ) -> dict[str, Any]:
        """Reject a user's access request for a gated repository."""
        plural = _gated_plural_type(repo_type)
        payload: dict[str, Any] = {"user": user, "status": "rejected"}
        if rejection_reason is not None:
            payload["rejectionReason"] = rejection_reason
        resp = self.http.request(
            "POST",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/user-access-request/handle",
            json=payload,
        )
        return cast(dict[str, Any], resp.json())

    def cancel_access_request(
        self,
        repo_id: str,
        user: str,
        *,
        repo_type: str = "model",
    ) -> dict[str, Any]:
        """Reset a user's accepted/rejected access request back to pending."""
        plural = _gated_plural_type(repo_type)
        resp = self.http.request(
            "POST",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/user-access-request/handle",
            json={"user": user, "status": "pending"},
        )
        return cast(dict[str, Any], resp.json())

    def grant_access(
        self,
        repo_id: str,
        user: str,
        *,
        repo_type: str = "model",
    ) -> dict[str, Any]:
        """Directly grant a user access to a gated repository."""
        plural = _gated_plural_type(repo_type)
        resp = self.http.request(
            "POST",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/user-access-request/grant",
            json={"user": user},
        )
        return cast(dict[str, Any], resp.json())

    def report_repo(
        self,
        repo_id: str,
        *,
        category: str,
        description: str,
        repo_type: str = "model",
        reporter_type: str | None = None,
        reporter_name: str | None = None,
        reporter_email: str | None = None,
        reporter_organization: str | None = None,
        evidence_urls: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Submit a content or compliance report for a repository."""
        if category not in REPORT_CATEGORIES:
            raise ValueError(
                f"Unsupported report category {category!r}; expected one of: "
                f"{', '.join(REPORT_CATEGORIES)}"
            )
        plural = _plural_type(repo_type)
        payload: dict[str, Any] = {
            "category": category,
            "description": description,
        }
        if reporter_type is not None:
            payload["reporterType"] = reporter_type
        if reporter_name is not None:
            payload["reporterName"] = reporter_name
        if reporter_email is not None:
            payload["reporterEmail"] = reporter_email
        if reporter_organization is not None:
            payload["reporterOrganization"] = reporter_organization
        if evidence_urls is not None:
            payload["evidenceUrls"] = list(evidence_urls)
        resp = self.http.request(
            "POST",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/report",
            json=payload,
        )
        return cast(dict[str, Any], resp.json())

    # ------------------------------------------------------------------
    # Listing and search
    # ------------------------------------------------------------------
    def _list_repos_page(
        self,
        repo_type: str,
        *,
        search: str | None = None,
        author: str | None = None,
        filter: list[str] | str | None = None,
        gated: bool | None = None,
        sort: str | None = None,
        direction: int | str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[RepoInfo], int | None]:
        plural = _plural_type(repo_type)
        params: list[tuple[str, Any]] = [("offset", offset), ("limit", min(limit, 500))]
        if search:
            params.append(("search", search))
        if author:
            params.append(("author", author))
        if gated is not None:
            params.append(("gated", "true" if gated else "false"))
        if sort:
            params.append(("sort", sort))
        if direction is not None:
            params.append(("direction", direction))
        if filter:
            filters = [filter] if isinstance(filter, str) else filter
            for f in filters:
                params.append(("filter", f))

        resp = self.http.request(
            "GET",
            f"{self.config.endpoint}/api/{plural}",
            params=params,
        )
        items = [RepoInfo.model_validate(item) for item in resp.json()]
        total_raw = resp.headers.get("x-total-count")
        total = int(total_raw) if total_raw and total_raw.isdigit() else None
        return items, total

    def _iter_repos(
        self,
        repo_type: str,
        *,
        search: str | None = None,
        author: str | None = None,
        filter: list[str] | str | None = None,
        gated: bool | None = None,
        sort: str | None = None,
        direction: int | str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> Iterator[RepoInfo]:
        """Yield repositories, following offset/limit up to X-Total-Count."""
        current_offset = offset
        page_limit = min(limit, 500)
        while True:
            items, total = self._list_repos_page(
                repo_type,
                search=search,
                author=author,
                filter=filter,
                gated=gated,
                sort=sort,
                direction=direction,
                offset=current_offset,
                limit=page_limit,
            )
            yield from items
            current_offset += len(items)
            if not items:
                return
            if total is not None and current_offset >= total:
                return

    def list_models(
        self,
        *,
        search: str | None = None,
        author: str | None = None,
        filter: list[str] | str | None = None,
        gated: bool | None = None,
        sort: str | None = None,
        direction: int | str | None = None,
        offset: int = 0,
        limit: int = 50,
        paginate: bool = False,
    ) -> list[RepoInfo]:
        """List model repositories."""
        if paginate:
            return list(
                self._iter_repos(
                    "model",
                    search=search,
                    author=author,
                    filter=filter,
                    gated=gated,
                    sort=sort,
                    direction=direction,
                    offset=offset,
                    limit=limit,
                )
            )
        items, _ = self._list_repos_page(
            "model",
            search=search,
            author=author,
            filter=filter,
            gated=gated,
            sort=sort,
            direction=direction,
            offset=offset,
            limit=limit,
        )
        return items

    def iter_models(
        self,
        *,
        search: str | None = None,
        author: str | None = None,
        filter: list[str] | str | None = None,
        gated: bool | None = None,
        sort: str | None = None,
        direction: int | str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> Iterator[RepoInfo]:
        """Iterate model repositories across all pages."""
        return self._iter_repos(
            "model",
            search=search,
            author=author,
            filter=filter,
            gated=gated,
            sort=sort,
            direction=direction,
            offset=offset,
            limit=limit,
        )

    def list_datasets(
        self,
        *,
        search: str | None = None,
        author: str | None = None,
        filter: list[str] | str | None = None,
        gated: bool | None = None,
        sort: str | None = None,
        direction: int | str | None = None,
        offset: int = 0,
        limit: int = 50,
        paginate: bool = False,
    ) -> list[RepoInfo]:
        """List dataset repositories."""
        if paginate:
            return list(
                self._iter_repos(
                    "dataset",
                    search=search,
                    author=author,
                    filter=filter,
                    gated=gated,
                    sort=sort,
                    direction=direction,
                    offset=offset,
                    limit=limit,
                )
            )
        items, _ = self._list_repos_page(
            "dataset",
            search=search,
            author=author,
            filter=filter,
            gated=gated,
            sort=sort,
            direction=direction,
            offset=offset,
            limit=limit,
        )
        return items

    def iter_datasets(
        self,
        *,
        search: str | None = None,
        author: str | None = None,
        filter: list[str] | str | None = None,
        gated: bool | None = None,
        sort: str | None = None,
        direction: int | str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> Iterator[RepoInfo]:
        """Iterate dataset repositories across all pages."""
        return self._iter_repos(
            "dataset",
            search=search,
            author=author,
            filter=filter,
            gated=gated,
            sort=sort,
            direction=direction,
            offset=offset,
            limit=limit,
        )

    def list_containers(
        self,
        *,
        search: str | None = None,
        author: str | None = None,
        filter: list[str] | str | None = None,
        sort: str | None = None,
        direction: int | str | None = None,
        offset: int = 0,
        limit: int = 50,
        paginate: bool = False,
    ) -> list[RepoInfo]:
        """List container repositories."""
        if paginate:
            return list(
                self._iter_repos(
                    "container",
                    search=search,
                    author=author,
                    filter=filter,
                    sort=sort,
                    direction=direction,
                    offset=offset,
                    limit=limit,
                )
            )
        items, _ = self._list_repos_page(
            "container",
            search=search,
            author=author,
            filter=filter,
            sort=sort,
            direction=direction,
            offset=offset,
            limit=limit,
        )
        return items

    def iter_containers(
        self,
        *,
        search: str | None = None,
        author: str | None = None,
        filter: list[str] | str | None = None,
        sort: str | None = None,
        direction: int | str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> Iterator[RepoInfo]:
        """Iterate container repositories across all pages."""
        return self._iter_repos(
            "container",
            search=search,
            author=author,
            filter=filter,
            sort=sort,
            direction=direction,
            offset=offset,
            limit=limit,
        )

    def list_checkpoints(
        self,
        *,
        search: str | None = None,
        author: str | None = None,
        filter: list[str] | str | None = None,
        sort: str | None = None,
        direction: int | str | None = None,
        offset: int = 0,
        limit: int = 50,
        paginate: bool = False,
    ) -> list[RepoInfo]:
        """List checkpoint repositories attached to the caller's training runs."""
        if paginate:
            return list(
                self._iter_repos(
                    "checkpoint",
                    search=search,
                    author=author,
                    filter=filter,
                    sort=sort,
                    direction=direction,
                    offset=offset,
                    limit=limit,
                )
            )
        items, _ = self._list_repos_page(
            "checkpoint",
            search=search,
            author=author,
            filter=filter,
            sort=sort,
            direction=direction,
            offset=offset,
            limit=limit,
        )
        return items

    def iter_checkpoints(
        self,
        *,
        search: str | None = None,
        author: str | None = None,
        filter: list[str] | str | None = None,
        sort: str | None = None,
        direction: int | str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> Iterator[RepoInfo]:
        """Iterate checkpoint repositories across all pages."""
        return self._iter_repos(
            "checkpoint",
            search=search,
            author=author,
            filter=filter,
            sort=sort,
            direction=direction,
            offset=offset,
            limit=limit,
        )

    def list_tags(self, *, repo_type: str = "model") -> list[dict[str, Any]]:
        """List available tag vocabulary and counts for a repository type."""
        plural = _plural_type(repo_type)
        resp = self.http.request("GET", f"{self.config.endpoint}/api/{plural}/tags")
        data = resp.json()
        if isinstance(data, dict):
            return cast(list[dict[str, Any]], data.get("tags", data))
        return cast(list[dict[str, Any]], data)

    def search(
        self,
        query: str = "",
        *,
        repo_type: str | None = None,
        author: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> Any:
        """Run hybrid lexical and semantic search across repositories."""
        params: dict[str, Any] = {"q": query, "offset": offset, "limit": limit}
        if repo_type:
            params["repo_type"] = repo_type
        if author:
            params["author"] = author
        resp = self.http.request("GET", f"{self.config.endpoint}/api/search", params=params)
        return resp.json()

    def semantic_search(
        self,
        query: str,
        *,
        repo_type: str | None = None,
        threshold: float | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> Any:
        """Run semantic search across repositories."""
        params: dict[str, Any] = {"query": query, "offset": offset, "limit": limit}
        if repo_type:
            params["repo_type"] = repo_type
        if threshold is not None:
            params["threshold"] = threshold
        resp = self.http.request(
            "GET", f"{self.config.endpoint}/api/search/semantic", params=params
        )
        return resp.json()

    # ------------------------------------------------------------------
    # Files and revisions
    # ------------------------------------------------------------------
    def list_repo_tree(
        self,
        repo_id: str,
        *,
        path: str | None = None,
        recursive: bool = False,
        revision: str = "main",
        repo_type: str = "model",
    ) -> list[RepoFile]:
        """List files and directories in a repository tree."""
        plural = _plural_type(repo_type)
        params: dict[str, Any] = {}
        if path:
            params["path"] = path
        if recursive:
            params["recursive"] = "true"
        resp = self.http.request(
            "GET",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/tree/{revision}",
            params=params or None,
        )
        return [RepoFile.model_validate(item) for item in resp.json()]

    def list_repo_files(
        self,
        repo_id: str,
        *,
        revision: str = "main",
        repo_type: str = "model",
    ) -> list[str]:
        """List all file paths in a repository revision."""
        entries = self.list_repo_tree(
            repo_id, recursive=True, revision=revision, repo_type=repo_type
        )
        return [e.path for e in entries if e.type == "file"]

    def get_paths_info(
        self,
        repo_id: str,
        paths: list[str],
        *,
        revision: str = "main",
        expand: bool = False,
        repo_type: str = "model",
    ) -> list[RepoFile]:
        """Retrieve file metadata for specific paths in a repository revision."""
        plural = _plural_type(repo_type)
        resp = self.http.request(
            "POST",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/paths-info/{revision}",
            json={"paths": paths, "expand": expand},
        )
        return [RepoFile.model_validate(item) for item in resp.json()]

    def list_repo_refs(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
    ) -> RepoRefs:
        """List branches, tags, converts, and pull requests for a repository."""
        plural = _plural_type(repo_type)
        resp = self.http.request("GET", f"{self.config.endpoint}/api/{plural}/{repo_id}/refs")
        return RepoRefs.model_validate(resp.json())

    def create_tag(
        self,
        repo_id: str,
        tag: str,
        *,
        revision: str = "main",
        message: str | None = None,
        repo_type: str = "model",
    ) -> dict[str, Any]:
        """Create a tag on a repository revision."""
        plural = _plural_type(repo_type)
        payload: dict[str, Any] = {"tag": tag}
        if message is not None:
            payload["message"] = message
        resp = self.http.request(
            "POST",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/tag/{revision}",
            json=payload,
        )
        return resp.json() if resp.content else {"tag": tag, "revision": revision}

    def delete_tag(
        self,
        repo_id: str,
        tag: str,
        *,
        repo_type: str = "model",
    ) -> dict[str, Any]:
        """Delete a tag from a repository."""
        plural = _plural_type(repo_type)
        resp = self.http.request(
            "DELETE",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/tag/{tag}",
        )
        return resp.json() if resp.content else {"deleted": True, "tag": tag}

    def create_branch(
        self,
        repo_id: str,
        branch: str,
        *,
        starting_point: str = "main",
        repo_type: str = "model",
    ) -> dict[str, Any]:
        """Create a branch from starting_point."""
        plural = _plural_type(repo_type)
        resp = self.http.request(
            "POST",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/branch/{branch}",
            json={"startingPoint": starting_point},
        )
        return resp.json() if resp.content else {"branch": branch, "startingPoint": starting_point}

    def delete_branch(
        self,
        repo_id: str,
        branch: str,
        *,
        repo_type: str = "model",
    ) -> dict[str, Any]:
        """Delete a non-default branch from a repository."""
        plural = _plural_type(repo_type)
        resp = self.http.request(
            "DELETE",
            f"{self.config.endpoint}/api/{plural}/{repo_id}/branch/{branch}",
        )
        return resp.json() if resp.content else {"deleted": True, "branch": branch}

    # ------------------------------------------------------------------
    # Upload and download (OCI data plane + resolve)
    # ------------------------------------------------------------------
    def _existing_manifest_layers(
        self, oci_name: str, revision: str, bearer: str | None
    ) -> list[dict[str, Any]]:
        try:
            manifest = self.oci.fetch_manifest(oci_name, revision, bearer)
            return list(manifest.get("layers", []))
        except RepositoryNotFoundError:
            return []

    def upload_file(
        self,
        path_or_fileobj: str | Path | bytes | BinaryIO,
        path_in_repo: str,
        repo_id: str,
        *,
        repo_type: str = "model",
        revision: str = "main",
        commit_message: str | None = None,
        show_progress: bool | None = None,
    ) -> dict[str, Any]:
        """Upload a single file over OCI and materialize a commit on revision."""
        oci_name = oci_repo_name(repo_id, repo_type)
        bearer = self.oci.get_bearer_token(oci_name, actions="pull,push")
        existing_layers = self._existing_manifest_layers(oci_name, revision, bearer)

        clean_repo_path = path_in_repo.strip("/")
        temp_path: Path | None = None
        try:
            if isinstance(path_or_fileobj, (str, Path)):
                local_path = Path(path_or_fileobj)
            elif isinstance(path_or_fileobj, bytes):
                fd, raw_tmp = tempfile.mkstemp(prefix="dshub_upload_")
                os.close(fd)
                temp_path = Path(raw_tmp)
                temp_path.write_bytes(path_or_fileobj)
                local_path = temp_path
            else:
                fd, raw_tmp = tempfile.mkstemp(prefix="dshub_upload_")
                os.close(fd)
                temp_path = Path(raw_tmp)
                with temp_path.open("wb") as out:
                    shutil.copyfileobj(path_or_fileobj, out)
                local_path = temp_path

            digest, size = self.oci.upload_blob_file(
                oci_name,
                local_path,
                bearer,
                show_progress=show_progress,
                desc=clean_repo_path,
            )
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

        new_layer = {
            "mediaType": "application/octet-stream",
            "digest": digest,
            "size": size,
            "annotations": {"org.opencontainers.image.title": clean_repo_path},
        }
        layers = [
            layer
            for layer in existing_layers
            if (layer.get("annotations") or {}).get("org.opencontainers.image.title")
            != clean_repo_path
        ]
        layers.append(new_layer)

        return self.oci.push_manifest(
            oci_name,
            repo_type,
            revision,
            layers,
            bearer,
            commit_message=commit_message or f"Upload {clean_repo_path}",
        )

    def upload_folder(
        self,
        folder_path: str | Path,
        repo_id: str,
        *,
        path_in_repo: str | None = None,
        repo_type: str = "model",
        revision: str = "main",
        commit_message: str | None = None,
        allow_patterns: list[str] | None = None,
        ignore_patterns: list[str] | None = None,
        delete_patterns: list[str] | str | None = None,
        show_progress: bool | None = None,
        max_workers: int = 4,
    ) -> dict[str, Any]:
        """Upload all matching files in a local folder over OCI as one commit."""
        root = Path(folder_path)
        if not root.is_dir():
            raise FileNotFoundError(f"Folder does not exist: {root}")

        prefix = path_in_repo.strip("/") if path_in_repo else ""

        oci_name = oci_repo_name(repo_id, repo_type)
        bearer = self.oci.get_bearer_token(oci_name, actions="pull,push")
        existing_layers = self._existing_manifest_layers(oci_name, revision, bearer)

        layer_map: dict[str, dict[str, Any]] = {}
        for layer in existing_layers:
            title = (layer.get("annotations") or {}).get("org.opencontainers.image.title")
            if title:
                layer_map[title] = layer

        if delete_patterns:
            patterns = [delete_patterns] if isinstance(delete_patterns, str) else delete_patterns
            for title in list(layer_map):
                if prefix:
                    if not title.startswith(f"{prefix}/"):
                        continue
                    rel_title = title[len(prefix) + 1 :]
                else:
                    rel_title = title
                if any(fnmatch.fnmatch(rel_title, pat) for pat in patterns):
                    del layer_map[title]

        files_to_upload: list[tuple[Path, str]] = []
        for item in sorted(root.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(root).as_posix()
            if rel.startswith(".git/"):
                continue
            if not _matches_patterns(rel, allow_patterns, ignore_patterns):
                continue
            target_rel = f"{prefix}/{rel}" if prefix else rel
            files_to_upload.append((item, target_rel))

        def _layer(rel_path: str, digest: str, size: int) -> dict[str, Any]:
            return {
                "mediaType": "application/octet-stream",
                "digest": digest,
                "size": size,
                "annotations": {"org.opencontainers.image.title": rel_path},
            }

        if max_workers > 1 and len(files_to_upload) > 1:
            total_bytes = sum(p.stat().st_size for p, _ in files_to_upload)

            def _upload_one(item: tuple[Path, str]) -> tuple[tuple[str, dict[str, Any]], int]:
                local_file, rel_path = item
                digest, size = self.oci.upload_blob_file(
                    oci_name,
                    local_file,
                    bearer,
                    show_progress=False,
                    desc=rel_path,
                )
                return (rel_path, _layer(rel_path, digest, size)), size

            results = _run_concurrently(
                files_to_upload,
                _upload_one,
                max_workers=max_workers,
                total_bytes=total_bytes,
                desc=root.name,
                show_progress=show_progress,
            )
            for rel_path, layer in results:
                layer_map[rel_path] = layer
        else:
            for local_file, rel_path in files_to_upload:
                digest, size = self.oci.upload_blob_file(
                    oci_name,
                    local_file,
                    bearer,
                    show_progress=show_progress,
                    desc=rel_path,
                )
                layer_map[rel_path] = _layer(rel_path, digest, size)

        layers = list(layer_map.values())
        return self.oci.push_manifest(
            oci_name,
            repo_type,
            revision,
            layers,
            bearer,
            commit_message=commit_message or f"Upload folder {root.name}",
        )

    def delete_file(
        self,
        path_in_repo: str,
        repo_id: str,
        *,
        repo_type: str = "model",
        revision: str = "main",
        commit_message: str | None = None,
    ) -> dict[str, Any]:
        """Delete a file by publishing an updated OCI manifest without that layer."""
        clean_path = path_in_repo.strip("/")
        oci_name = oci_repo_name(repo_id, repo_type)
        bearer = self.oci.get_bearer_token(oci_name, actions="pull,push")
        manifest = self.oci.fetch_manifest(oci_name, revision, bearer)
        layers = list(manifest.get("layers", []))
        remaining = [
            layer
            for layer in layers
            if (layer.get("annotations") or {}).get("org.opencontainers.image.title") != clean_path
        ]
        if len(remaining) == len(layers):
            raise EntryNotFoundError(f"Entry '{clean_path}' not found in {repo_id}@{revision}.")
        return self.oci.push_manifest(
            oci_name,
            repo_type,
            revision,
            remaining,
            bearer,
            commit_message=commit_message or f"Delete {clean_path}",
        )

    def ds_hub_download(
        self,
        repo_id: str,
        filename: str,
        *,
        repo_type: str = "model",
        revision: str = "main",
        cache_dir: str | Path | None = None,
        local_dir: str | Path | None = None,
        force_download: bool = False,
        show_progress: bool | None = None,
        local_files_only: bool = False,
    ) -> Path:
        """Download a single file via the resolve endpoint into cache or local_dir."""
        clean_file = filename.lstrip("/")
        effective_cache = cache_dir if cache_dir is not None else self.config.cache_dir
        repo_dir = repo_cache_dir(repo_id, repo_type, cache_dir=effective_cache)

        if self.config.offline or local_files_only:
            if local_dir is not None:
                candidate = safe_join(Path(local_dir), clean_file)
                if candidate.is_file():
                    return candidate
            cached_commit = read_ref(repo_dir, revision) or revision
            cached_file = safe_join(repo_dir / "snapshots" / cached_commit, clean_file)
            if cached_file.exists():
                return cached_file
            raise OfflineError(
                f"File '{clean_file}' for {repo_id}@{revision} is not in cache while offline."
            )

        prefix = "" if repo_type == "model" else f"/{_plural_type(repo_type)}"
        resolve_url = f"{self.config.endpoint}{prefix}/{repo_id}/resolve/{revision}/{clean_file}"

        head_resp = self.http.request(
            "HEAD",
            resolve_url,
            follow_redirects=False,
            raise_errors=True,
        )
        commit_sha = head_resp.headers.get("x-repo-commit") or revision
        oid = (
            head_resp.headers.get("x-linked-etag")
            or head_resp.headers.get("etag")
            or hashlib.sha256(f"{commit_sha}:{clean_file}".encode()).hexdigest()
        ).strip('"')
        size_hdr = head_resp.headers.get("x-linked-size") or head_resp.headers.get("content-length")
        expected_size = int(size_hdr) if size_hdr and size_hdr.isdigit() else None

        if local_dir is not None:
            dest_path = safe_join(Path(local_dir), clean_file)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if not force_download and dest_path.is_file() and expected_size is not None:
                if dest_path.stat().st_size == expected_size:
                    return dest_path
            self._download_resolve_stream(
                resolve_url,
                dest_path,
                expected_size=expected_size,
                show_progress=show_progress,
                force_download=force_download,
            )
            return dest_path

        snapshot_file = safe_join(repo_dir / "snapshots" / commit_sha, clean_file)
        if not force_download and snapshot_file.exists():
            write_ref(repo_dir, revision, commit_sha)
            return snapshot_file

        blob_path = blob_path_for_oid(repo_dir, oid)
        if not force_download and blob_path.is_file():
            link_or_copy_blob(blob_path, snapshot_file)
            write_ref(repo_dir, revision, commit_sha)
            return snapshot_file

        blob_path.parent.mkdir(parents=True, exist_ok=True)
        digest = self._download_resolve_stream(
            resolve_url,
            blob_path,
            expected_size=expected_size,
            show_progress=show_progress,
            force_download=force_download,
        )
        hex_oid = normalize_oid(oid).lower()
        is_sha256_oid = len(hex_oid) == 64 and all(c in "0123456789abcdef" for c in hex_oid)
        if is_sha256_oid:
            if digest != f"sha256:{hex_oid}":
                blob_path.unlink(missing_ok=True)
                raise DualStateHubError(
                    f"Resolved oid {hex_oid} does not match content sha256 {digest[7:]}."
                )
            final_blob_path = blob_path
        else:
            # Re-key non-LFS blobs by sha256 so resolve and OCI snapshot_download share blobs.
            final_blob_path = blob_path_for_oid(repo_dir, digest)
            if final_blob_path != blob_path:
                final_blob_path.parent.mkdir(parents=True, exist_ok=True)
                with locked(final_blob_path):
                    if not final_blob_path.exists():
                        blob_path.replace(final_blob_path)
                    else:
                        blob_path.unlink(missing_ok=True)

        link_or_copy_blob(final_blob_path, snapshot_file)
        write_ref(repo_dir, revision, commit_sha)
        return snapshot_file

    def _download_resolve_stream(
        self,
        resolve_url: str,
        dest_path: Path,
        *,
        expected_size: int | None = None,
        show_progress: bool | None = None,
        force_download: bool = False,
    ) -> str:
        """Download a resolve endpoint stream, preserving auth on same-origin hops only."""
        tmp_path = dest_path.with_name(dest_path.name + ".incomplete")
        initial_origin = _url_origin(resolve_url)
        with locked(dest_path):
            if force_download:
                tmp_path.unlink(missing_ok=True)
            offset = tmp_path.stat().st_size if tmp_path.exists() else 0
            range_resets = 0
            stream_retries = 0
            redirects = 0
            current_url = resolve_url
            allow_auth = True
            while True:
                headers = {"Range": f"bytes={offset}-"} if offset > 0 else None
                try:
                    with self.http.stream(
                        "GET",
                        current_url,
                        headers=headers,
                        include_auth=allow_auth,
                        follow_redirects=False,
                    ) as resp:
                        if resp.status_code in (301, 302, 303, 307, 308):
                            target = resp.headers.get("location")
                            if not target:
                                raise DualStateHubError("Resolve redirect missing Location header.")
                            if redirects >= _MAX_RESOLVE_REDIRECTS:
                                raise DualStateHubError(
                                    "Too many redirects while resolving download URL."
                                )
                            next_url = urljoin(current_url, target)
                            allow_auth = allow_auth and (_url_origin(next_url) == initial_origin)
                            current_url = next_url
                            redirects += 1
                            continue
                        if resp.status_code == 416:
                            if (
                                expected_size is not None
                                and offset == expected_size
                                and tmp_path.exists()
                            ):
                                break
                            if range_resets >= 2:
                                raise DualStateHubError(
                                    f"Server repeatedly returned HTTP 416 for {dest_path.name}."
                                )
                            range_resets += 1
                            tmp_path.unlink(missing_ok=True)
                            offset = 0
                            continue
                        if resp.status_code in (200, 206):
                            self._write_resolve_response(
                                resp,
                                tmp_path,
                                offset,
                                expected_size=expected_size,
                                show_progress=show_progress,
                                desc=dest_path.name,
                            )
                            break
                        resp.read()
                        raise_for_status(resp)
                except httpx.TransportError as exc:
                    if stream_retries >= self.http.max_retries or not _is_transient_error(exc):
                        raise
                    stream_retries += 1
                    offset = tmp_path.stat().st_size if tmp_path.exists() else 0
                    time.sleep(_backoff_delay(stream_retries, None))
                    continue

            digest, size = sha256_file(tmp_path)
            if expected_size is not None and size != expected_size:
                tmp_path.unlink(missing_ok=True)
                raise DualStateHubError(
                    f"Download size mismatch for {dest_path.name}: "
                    f"expected {expected_size}, got {size}."
                )
            tmp_path.replace(dest_path)
            return digest

    def _write_resolve_response(
        self,
        resp: httpx.Response,
        tmp_path: Path,
        offset: int,
        *,
        expected_size: int | None,
        show_progress: bool | None,
        desc: str,
    ) -> None:
        """Write a streaming 200 or 206 resolve response into tmp_path."""
        if resp.status_code == 206:
            _verify_content_range(resp.headers, offset)
            mode = "ab"
            resume_from = offset
        else:
            mode = "wb"
            resume_from = 0

        total = expected_size
        if total is None:
            cl = resp.headers.get("content-length")
            if cl and cl.isdigit():
                total = int(cl) + (resume_from if mode == "ab" else 0)

        disabled = (not show_progress) if show_progress is not None else (not os.isatty(1))
        with (
            tmp_path.open(mode) as fh,
            tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                desc=desc,
                disable=disabled,
                initial=resume_from,
            ) as pbar,
        ):
            for chunk in resp.iter_bytes():
                fh.write(chunk)
                pbar.update(len(chunk))

    def snapshot_download(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
        revision: str = "main",
        cache_dir: str | Path | None = None,
        local_dir: str | Path | None = None,
        allow_patterns: list[str] | None = None,
        ignore_patterns: list[str] | None = None,
        force_download: bool = False,
        show_progress: bool | None = None,
        max_workers: int = 4,
        local_files_only: bool = False,
    ) -> Path:
        """Download a full repository snapshot over OCI into the cache or local_dir."""
        effective_cache = cache_dir if cache_dir is not None else self.config.cache_dir
        repo_dir = repo_cache_dir(repo_id, repo_type, cache_dir=effective_cache)

        if self.config.offline or local_files_only:
            if local_dir is not None and Path(local_dir).is_dir():
                return Path(local_dir)
            cached_commit = read_ref(repo_dir, revision) or revision
            snap_dir = repo_dir / "snapshots" / cached_commit
            if snap_dir.is_dir():
                return snap_dir
            raise OfflineError(f"Snapshot for {repo_id}@{revision} is not in cache while offline.")

        info = self.repo_info(repo_id, repo_type=repo_type, revision=revision)
        commit_sha = info.sha or revision

        oci_name = oci_repo_name(repo_id, repo_type)
        bearer = self.oci.get_bearer_token(oci_name, actions="pull")
        manifest = self.oci.fetch_manifest(oci_name, revision, bearer)
        layers = manifest.get("layers", [])

        matched: list[tuple[str, dict[str, Any]]] = []
        for layer in layers:
            title = (layer.get("annotations") or {}).get("org.opencontainers.image.title")
            if not title:
                continue
            if not _matches_patterns(title, allow_patterns, ignore_patterns):
                continue
            matched.append((title, layer))

        if local_dir is not None:
            out_dir = Path(local_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            def _download_local(
                pair: tuple[str, dict[str, Any]], show_progress_flag: bool | None
            ) -> tuple[None, int]:
                title, layer = pair
                dest = safe_join(out_dir, title)
                digest = layer["digest"]
                size = layer.get("size") or 0
                if not force_download and dest.is_file():
                    existing_digest, _ = sha256_file(dest)
                    if existing_digest == digest:
                        return None, size
                self.oci.download_blob(
                    oci_name,
                    digest,
                    dest,
                    bearer,
                    expected_size=layer.get("size"),
                    show_progress=show_progress_flag,
                    desc=title,
                    force_download=force_download,
                )
                return None, size

            if max_workers > 1 and len(matched) > 1:
                total_bytes = sum(layer.get("size") or 0 for _, layer in matched)
                _run_concurrently(
                    matched,
                    lambda p: _download_local(p, False),
                    max_workers=max_workers,
                    total_bytes=total_bytes,
                    desc=repo_id,
                    show_progress=show_progress,
                )
            else:
                for pair in matched:
                    _download_local(pair, show_progress)
            return out_dir

        snapshot_dir = repo_dir / "snapshots" / commit_sha
        snapshot_dir.mkdir(parents=True, exist_ok=True)

        def _download_cache(
            pair: tuple[str, dict[str, Any]], show_progress_flag: bool | None
        ) -> tuple[None, int]:
            title, layer = pair
            target_file = safe_join(snapshot_dir, title)
            digest = layer["digest"]
            size = layer.get("size") or 0
            blob_path = blob_path_for_oid(repo_dir, digest)
            if force_download or not blob_path.is_file():
                self.oci.download_blob(
                    oci_name,
                    digest,
                    blob_path,
                    bearer,
                    expected_size=layer.get("size"),
                    show_progress=show_progress_flag,
                    desc=title,
                    force_download=force_download,
                )
            link_or_copy_blob(blob_path, target_file)
            return None, size

        if max_workers > 1 and len(matched) > 1:
            total_bytes = sum(layer.get("size") or 0 for _, layer in matched)
            _run_concurrently(
                matched,
                lambda p: _download_cache(p, False),
                max_workers=max_workers,
                total_bytes=total_bytes,
                desc=repo_id,
                show_progress=show_progress,
            )
        else:
            for pair in matched:
                _download_cache(pair, show_progress)

        write_ref(repo_dir, revision, commit_sha)
        return snapshot_dir

    # ------------------------------------------------------------------
    # Training runs and checkpoints
    # ------------------------------------------------------------------
    def _training_run_call(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: Any = None,
    ) -> httpx.Response:
        try:
            return self.http.request(
                method, f"{self.config.endpoint}{path}", json=json, params=params
            )
        except RepositoryNotFoundError as exc:
            raise _translate_run_not_found(exc) from exc

    def list_training_frameworks(self) -> list[dict[str, Any]]:
        """Return the server's static training framework catalogue."""
        resp = self._training_run_call("GET", "/api/training-runs/frameworks")
        payload = resp.json()
        entries = payload.get("frameworks") if isinstance(payload, dict) else payload
        if not isinstance(entries, list):
            raise ValidationError("training framework catalogue response must be a list")
        return cast(list[dict[str, Any]], entries)

    def create_training_run(
        self,
        *,
        namespace: str | None = None,
        organization: str | None = None,
        title: str | None = None,
        mode: str = "local",
        framework: str | None = None,
        base_model: RepoRef | dict[str, Any] | None = None,
        base_model_ref: str | None = None,
        datasets: Sequence[RepoRef | dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TrainingRun:
        """Create a training run owned by the caller's personal or org namespace."""
        payload: dict[str, Any] = {"mode": mode}
        if title is not None:
            payload["title"] = title
        if namespace is not None:
            payload["namespace"] = namespace
        if organization is not None:
            payload["organization"] = organization
        if framework is not None:
            payload["framework"] = framework
        if base_model is not None:
            payload["base_model"] = (
                base_model.model_dump() if isinstance(base_model, RepoRef) else dict(base_model)
            )
        if base_model_ref is not None:
            payload["base_model_ref"] = base_model_ref
        if datasets:
            payload["datasets"] = [
                entry.model_dump() if isinstance(entry, RepoRef) else dict(entry)
                for entry in datasets
            ]
        if metadata is not None:
            payload["metadata"] = metadata
        resp = self._training_run_call("POST", "/api/training-runs", json=payload)
        return TrainingRun.model_validate(resp.json())

    def _list_training_runs_page(
        self,
        *,
        scope: str | None = None,
        status: str | None = None,
        namespace: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[TrainingRun], int | None]:
        params: dict[str, Any] = {"offset": offset, "limit": min(limit, 500)}
        if scope is not None:
            params["scope"] = scope
        if status is not None:
            params["status"] = status
        if namespace is not None:
            params["namespace"] = namespace
        resp = self._training_run_call("GET", "/api/training-runs", params=params)
        items = [TrainingRun.model_validate(item) for item in resp.json()]
        total_raw = resp.headers.get("x-total-count")
        total = int(total_raw) if total_raw and total_raw.isdigit() else None
        return items, total

    def list_training_runs(
        self,
        *,
        scope: str | None = None,
        status: str | None = None,
        namespace: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[TrainingRun]:
        """List training runs visible to the authenticated caller."""
        items, _ = self._list_training_runs_page(
            scope=scope, status=status, namespace=namespace, offset=offset, limit=limit
        )
        return items

    def iter_training_runs(
        self,
        *,
        scope: str | None = None,
        status: str | None = None,
        namespace: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Iterator[TrainingRun]:
        """Iterate training runs across all pages."""
        current_offset = offset
        page_limit = min(limit, 500)
        while True:
            items, total = self._list_training_runs_page(
                scope=scope,
                status=status,
                namespace=namespace,
                offset=current_offset,
                limit=page_limit,
            )
            yield from items
            current_offset += len(items)
            if not items:
                return
            if total is not None and current_offset >= total:
                return

    def get_training_run(self, run_id: str) -> TrainingRun:
        """Fetch a training run with its members and attached checkpoint repos."""
        resp = self._training_run_call("GET", f"/api/training-runs/{run_id}")
        return TrainingRun.model_validate(resp.json())

    def update_training_run(
        self,
        run_id: str,
        *,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        status: str | None = None,
    ) -> TrainingRun:
        """Edit a run's title, metadata or status."""
        payload: dict[str, Any] = {}
        if title is not None:
            payload["title"] = title
        if metadata is not None:
            payload["metadata"] = metadata
        if status is not None:
            payload["status"] = status
        if not payload:
            raise ValueError("nothing to update")
        resp = self._training_run_call("PATCH", f"/api/training-runs/{run_id}", json=payload)
        return TrainingRun.model_validate(resp.json())

    def archive_training_run(self, run_id: str) -> TrainingRun:
        """Archive a training run, blocking further joins and uploads."""
        return self.update_training_run(run_id, status="archived")

    def delete_training_run(self, run_id: str) -> dict[str, Any]:
        """Delete a training run, detaching (but keeping) its checkpoint repos."""
        resp = self._training_run_call("DELETE", f"/api/training-runs/{run_id}")
        return cast(dict[str, Any], resp.json())

    def join_training_run(self, run_id: str) -> TrainingRun:
        """Join a training run as a participant."""
        resp = self._training_run_call("POST", f"/api/training-runs/{run_id}/join")
        return TrainingRun.model_validate(resp.json())

    def leave_training_run(self, run_id: str) -> dict[str, Any]:
        """Leave a training run, detaching the caller's attached repos."""
        resp = self._training_run_call("POST", f"/api/training-runs/{run_id}/leave")
        return cast(dict[str, Any], resp.json())

    def training_run_members(self, run_id: str) -> list[TrainingRunMember]:
        """List the members of a training run."""
        resp = self._training_run_call("GET", f"/api/training-runs/{run_id}/members")
        data = resp.json()
        raw_members = data.get("members", data) if isinstance(data, dict) else data
        return [TrainingRunMember.model_validate(item) for item in raw_members]

    def remove_training_run_member(self, run_id: str, username: str) -> dict[str, Any]:
        """Remove a participant from a run, detaching their attached repos."""
        resp = self._training_run_call("DELETE", f"/api/training-runs/{run_id}/members/{username}")
        return cast(dict[str, Any], resp.json())

    def attach_checkpoint_repo(self, run_id: str, repo_id: str) -> dict[str, Any]:
        """Attach a checkpoint repository to a training run."""
        if "/" not in repo_id:
            raise ValueError("repository reference needs namespace/name")
        namespace, name = repo_id.strip("/").split("/", 1)
        resp = self._training_run_call(
            "POST",
            f"/api/training-runs/{run_id}/repos",
            json={"namespace": namespace, "name": name},
        )
        return cast(dict[str, Any], resp.json())

    def detach_checkpoint_repo(self, run_id: str, repo_id: str) -> dict[str, Any]:
        """Detach a checkpoint repository from a training run."""
        if "/" not in repo_id:
            raise ValueError("repository reference needs namespace/name")
        namespace, name = repo_id.strip("/").split("/", 1)
        resp = self._training_run_call(
            "DELETE", f"/api/training-runs/{run_id}/repos/{namespace}/{name}"
        )
        return cast(dict[str, Any], resp.json())

    def _checkpoint_summary(self, repo_id: str) -> dict[str, Any] | None:
        try:
            info = self.repo_info(repo_id, repo_type="checkpoint")
        except RepositoryNotFoundError:
            return None
        return info.checkpoint

    def _existing_checkpoint_labels(self, repo_id: str) -> set[str]:
        """Return checkpoint labels from the summary and the live repository tree.

        The checkpoint summary is built by the asynchronous indexer, so a push
        immediately followed by another push can see a stale summary. The live
        tree names every materialized label directory, so merging it prevents
        reusing an existing immutable label.
        """
        labels: set[str] = set()
        summary = self._checkpoint_summary(repo_id)
        if summary:
            for entry in summary.get("uploads") or []:
                if isinstance(entry, dict) and isinstance(entry.get("label"), str):
                    labels.add(entry["label"])
            seq = summary.get("next_upload_seq")
            if isinstance(seq, int) and seq > 1:
                labels.update(format_label("upload", n) for n in range(1, seq))
        try:
            tree = self.list_repo_tree(repo_id, repo_type="checkpoint")
        except RepositoryNotFoundError:
            return labels
        for entry in tree:
            path = entry.path.strip("/")
            if not path:
                continue
            if entry.type == "directory":
                labels.add(path)
            elif "/" in path:
                labels.add(path.split("/", 1)[0])
        return labels

    def list_checkpoint_uploads(
        self,
        repo_id: str,
        *,
        repo_type: str = "checkpoint",
    ) -> list[CheckpointUpload]:
        """List the validated uploads recorded in a checkpoint repository's summary."""
        if repo_type != "checkpoint":
            raise ValueError(f"Unsupported repo_type: {repo_type}")
        summary = self._checkpoint_summary(repo_id)
        if summary is None:
            raise RepositoryNotFoundError(f"Repository not found: {repo_id}", status_code=404)
        uploads = summary.get("uploads") or []
        return [
            CheckpointUpload.model_validate({"repo_id": repo_id, **entry})
            for entry in uploads
            if isinstance(entry, dict)
        ]

    def download_checkpoint(
        self,
        repo_id: str,
        *,
        revision: str = "main",
        local_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        allow_patterns: list[str] | None = None,
        ignore_patterns: list[str] | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        show_progress: bool | None = None,
        max_workers: int = 4,
    ) -> Path:
        """Download a checkpoint repository revision (or one label) into the cache or a dir."""
        return self.snapshot_download(
            repo_id,
            repo_type="checkpoint",
            revision=revision,
            cache_dir=cache_dir,
            local_dir=local_dir,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            force_download=force_download,
            local_files_only=local_files_only,
            show_progress=show_progress,
            max_workers=max_workers,
        )

    def _caller_username(self) -> str:
        info = self.whoami()
        for key in ("name", "username", "preferred_username"):
            value = info.get(key)
            if isinstance(value, str) and value:
                return value
        raise DualStateHubError("could not determine the authenticated username")

    def _resolve_checkpoint_repo(
        self,
        repo: str | None,
        *,
        namespace: str | None,
        run_id: str,
    ) -> str:
        if repo:
            cleaned = repo.strip("/")
            if "/" in cleaned:
                return cleaned
            caller = self._caller_username()
            return f"{namespace or caller}/{cleaned}"
        caller = self._caller_username()
        tail = run_id.rsplit("_", 1)[-1][-8:] or run_id[-8:]
        return f"{namespace or caller}/{tail}-{caller}"

    def _ensure_checkpoint_tag(self, repo_id: str, label: str) -> None:
        refs = self.list_repo_refs(repo_id, repo_type="checkpoint")
        if any(ref.name == label for ref in refs.tags):
            return
        try:
            self.create_tag(repo_id, label, revision="main", repo_type="checkpoint")
        except ConflictError:
            return

    def push_checkpoint(
        self,
        run_id: str,
        *,
        local_dir: str | Path | None = None,
        files: dict[str, str] | list[str | Path] | None = None,
        repo: str | None = None,
        label: str | None = None,
        kind: str = "checkpoint",
        metrics: dict[str, object] | None = None,
        primary_metric: str | None = None,
        metric_meta: dict[str, dict[str, object]] | None = None,
        artifacts: dict[str, str] | None = None,
        namespace: str | None = None,
        tag: bool = True,
        round: int | None = None,
        step: int | None = None,
        show_progress: bool | None = None,
        max_workers: int = 4,
    ) -> CheckpointUpload:
        """Upload one checkpoint round (files + manifests) and tag its label.

        Builds ``<label>/manifest.json`` and root ``run.json``, attaches the
        checkpoint repo to the run, pushes the files through the chunked OCI
        plane at ``revision=<label>`` (which materializes the commit and creates
        ``refs/tags/<label>``), and returns the parsed upload. With no explicit
        label, federated and simulation runs get the next ``round-NNNN`` label
        and local runs get the next ``upload-NNNNNN`` label.
        """
        if local_dir is None:
            raise ValueError("local_dir is required for push_checkpoint")
        validate_kind(kind)
        run = self.get_training_run(run_id)
        repo_id = self._resolve_checkpoint_repo(repo, namespace=namespace, run_id=run_id)
        existing_labels = self._existing_checkpoint_labels(repo_id)
        if label is None:
            chosen_label = next_label_with_prefix(existing_labels, default_label_prefix(run.mode))
        else:
            chosen_label = validate_label(label)
            if chosen_label in existing_labels:
                raise CheckpointManifestError(
                    f"upload label '{chosen_label}' already exists", status_code=409
                )
        entries = collect_checkpoint_files(
            local_dir, artifacts=artifacts, files=files, default_kind=kind
        )
        tool = f"dualstate-hub/{__version__}"
        staged = stage_checkpoint_upload(
            run,
            repo_id,
            chosen_label,
            entries,
            kind=kind,
            metrics=metrics,
            primary_metric=primary_metric,
            metric_meta=metric_meta,
            round_number=round,
            step=step,
            tool=tool,
        )
        try:
            try:
                self.create_checkpoint_repo(repo_id, run_id=run_id, private=True, exist_ok=True)
                self.attach_checkpoint_repo(run_id, repo_id)
                upload_res = self.upload_folder(
                    staged.root,
                    repo_id,
                    repo_type="checkpoint",
                    revision=chosen_label,
                    commit_message=f"Upload checkpoint {chosen_label}",
                    show_progress=show_progress,
                    max_workers=max_workers,
                )
                if tag:
                    self._ensure_checkpoint_tag(repo_id, chosen_label)
            except (ValidationError, ConflictError) as exc:
                if isinstance(exc, CheckpointManifestError):
                    raise
                raise CheckpointManifestError(
                    str(exc), status_code=exc.status_code, response=exc.response
                ) from exc
        finally:
            shutil.rmtree(staged.root, ignore_errors=True)
        manifest = staged.manifest
        return CheckpointUpload(
            repo_id=repo_id,
            label=chosen_label,
            kind=kind,
            round=manifest.round,
            step=manifest.step,
            created_at=manifest.created_at,
            metrics=dict(manifest.metrics),
            primary_metric=manifest.primary_metric,
            metric_meta=manifest.metric_meta,
            files=list(manifest.files),
            commit=upload_res.get("sha") or upload_res.get("digest"),
            manifest=manifest,
        )

    # ------------------------------------------------------------------
    # Organizations and account (monolith plane: hub.dualstate.eu/api)
    # ------------------------------------------------------------------
    def list_orgs(self) -> list[dict[str, Any]]:
        """List organizations for the authenticated user."""
        resp = self.http.request("GET", f"{self.config.hub_endpoint}/api/orgs")
        return cast(list[dict[str, Any]], resp.json())

    def create_org(self, slug: str, *, name: str | None = None) -> dict[str, Any]:
        """Create a new organization (requires an account token)."""
        payload: dict[str, Any] = {"slug": slug}
        if name is not None:
            payload["name"] = name
        resp = self.http.request(
            "POST",
            f"{self.config.hub_endpoint}/api/orgs",
            json=payload,
            auth_token=self.account_token,
        )
        return cast(dict[str, Any], resp.json())

    def org_members(self, org: str) -> list[dict[str, Any]]:
        """List members of an organization."""
        resp = self.http.request(
            "GET",
            f"{self.config.hub_endpoint}/api/orgs/{org}/members",
        )
        return cast(list[dict[str, Any]], resp.json())

    def list_hub_tokens(self) -> list[dict[str, Any]]:
        """List hub tokens for the authenticated account (requires an account token)."""
        resp = self.http.request(
            "GET",
            f"{self.config.hub_endpoint}/api/users/api-keys",
            auth_token=self.account_token,
        )
        return cast(list[dict[str, Any]], resp.json())

    def create_hub_token(
        self,
        name: str,
        *,
        scope: str = "write",
        expires_in_days: int | None = None,
        grants: list[dict[str, Any]] | None = None,
        allow_mcp: bool = False,
        allow_runtime_lease: bool = False,
    ) -> dict[str, Any]:
        """Create a hub token (requires an account token).

        ``scope`` is ``read`` or ``write`` for an account-wide token; pass
        ``grants`` instead for a namespace-scoped token. The secret is minted
        once and returned under ``key``.
        """
        payload: dict[str, Any] = {"name": name, "scope": scope}
        if expires_in_days is not None:
            payload["expires_in_days"] = expires_in_days
        if grants is not None:
            payload["grants"] = grants
        if allow_mcp:
            payload["allow_mcp"] = allow_mcp
        if allow_runtime_lease:
            payload["allow_runtime_lease"] = allow_runtime_lease
        resp = self.http.request(
            "POST",
            f"{self.config.hub_endpoint}/api/users/api-keys",
            json=payload,
            auth_token=self.account_token,
        )
        return cast(dict[str, Any], resp.json())

    def revoke_hub_token(self, token_id: str) -> dict[str, Any]:
        """Revoke a hub token by ID (requires an account token)."""
        resp = self.http.request(
            "DELETE",
            f"{self.config.hub_endpoint}/api/users/api-keys/{token_id}",
            auth_token=self.account_token,
        )
        return resp.json() if resp.content else {"revoked": True, "id": token_id}

    # ------------------------------------------------------------------
    # Attestation (read only)
    # ------------------------------------------------------------------
    def verify_attestation(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
        revision: str | None = None,
    ) -> dict[str, Any]:
        """Verify attestation evidence for a repository."""
        params: dict[str, Any] = {"repo_id": repo_id, "repo_type": repo_type}
        if revision:
            params["revision"] = revision
        resp = self.http.request(
            "GET",
            f"{self.config.endpoint}/api/certification/verify",
            params=params,
        )
        return cast(dict[str, Any], resp.json())


def login(
    token: str,
    *,
    endpoint: str | None = None,
    home_dir: str | Path | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Validate a hub token against /api/whoami-v2 and store it in credentials.json."""
    api = DualStateApi(
        token=token,
        endpoint=endpoint,
        home_dir=home_dir,
        transport=transport,
    )
    try:
        identity = api.whoami()
    finally:
        api.close()
    save_token(token, home_dir=home_dir)
    return identity


def logout(*, home_dir: str | Path | None = None) -> bool:
    """Remove the stored hub token from credentials.json."""
    return delete_token(home_dir=home_dir)


def ds_hub_download(
    repo_id: str,
    filename: str,
    *,
    repo_type: str = "model",
    revision: str = "main",
    cache_dir: str | Path | None = None,
    local_dir: str | Path | None = None,
    token: str | None = None,
    force_download: bool = False,
    local_files_only: bool = False,
) -> Path:
    """Download a single file from DualState Hub."""
    with DualStateApi(token=token, cache_dir=cache_dir) as api:
        return api.ds_hub_download(
            repo_id,
            filename,
            repo_type=repo_type,
            revision=revision,
            cache_dir=cache_dir,
            local_dir=local_dir,
            force_download=force_download,
            local_files_only=local_files_only,
        )


def snapshot_download(
    repo_id: str,
    *,
    repo_type: str = "model",
    revision: str = "main",
    cache_dir: str | Path | None = None,
    local_dir: str | Path | None = None,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
    token: str | None = None,
    force_download: bool = False,
    local_files_only: bool = False,
) -> Path:
    """Download a repository snapshot from DualState Hub over OCI."""
    with DualStateApi(token=token, cache_dir=cache_dir) as api:
        return api.snapshot_download(
            repo_id,
            repo_type=repo_type,
            revision=revision,
            cache_dir=cache_dir,
            local_dir=local_dir,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            force_download=force_download,
            local_files_only=local_files_only,
        )
