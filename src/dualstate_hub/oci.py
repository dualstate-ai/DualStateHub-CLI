"""Native OCI distribution client for DualState Hub data-plane transfers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import threading
import time
from pathlib import Path
from typing import Any, cast
from urllib.parse import urljoin, urlparse

import httpx
from tqdm import tqdm

from dualstate_hub.cache import locked
from dualstate_hub.errors import DualStateHubError, raise_for_status
from dualstate_hub.http import HttpClient, _backoff_delay, _is_transient_error

_DEFAULT_TOKEN_TTL_SECONDS = 60.0
_TOKEN_SAFETY_MARGIN_SECONDS = 30.0

CHUNK_SIZE = 16 * 1024 * 1024  # 16 MiB per Section 9.2
EMPTY_CONFIG_BYTES = b"{}"
EMPTY_CONFIG_DIGEST = "sha256:" + hashlib.sha256(EMPTY_CONFIG_BYTES).hexdigest()

OCI_MANIFEST_MEDIA_TYPE = "application/vnd.oci.image.manifest.v1+json"
OCI_INDEX_MEDIA_TYPE = "application/vnd.oci.image.index.v1+json"
OCI_EMPTY_CONFIG_MEDIA_TYPE = "application/vnd.oci.empty.v1+json"
DOCKER_MANIFEST_MEDIA_TYPE = "application/vnd.docker.distribution.manifest.v2+json"
DOCKER_LIST_MEDIA_TYPE = "application/vnd.docker.distribution.manifest.list.v2+json"

ACCEPT_MANIFEST = ", ".join(
    [
        OCI_MANIFEST_MEDIA_TYPE,
        OCI_INDEX_MEDIA_TYPE,
        DOCKER_MANIFEST_MEDIA_TYPE,
        DOCKER_LIST_MEDIA_TYPE,
    ]
)

_BEARER_PARAM_RE = re.compile(r'(\w+)="([^"]*)"')


def oci_repo_name(repo_id: str, repo_type: str = "model") -> str:
    """Map (repo_id, repo_type) to its lowercased OCI repository name."""
    lowered = repo_id.strip("/").lower()
    if repo_type == "model":
        return lowered
    if repo_type == "dataset":
        return f"datasets/{lowered}"
    if repo_type == "container":
        return f"containers/{lowered}"
    if repo_type == "checkpoint":
        return f"checkpoints/{lowered}"
    raise ValueError(f"Unsupported repo_type: {repo_type}")


def parse_www_authenticate(header_value: str) -> dict[str, str]:
    """Parse WWW-Authenticate: Bearer realm="...",service="..." parameters."""
    if not header_value:
        return {}
    return dict(_BEARER_PARAM_RE.findall(header_value))


def sha256_file(path: Path) -> tuple[str, int]:
    """Compute (sha256:{hex}, size_bytes) for a local file."""
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            hasher.update(chunk)
            total += len(chunk)
    return f"sha256:{hasher.hexdigest()}", total


def _progress_disabled(show_progress: bool | None) -> bool:
    if show_progress is not None:
        return not show_progress
    return not os.isatty(1)


def _verify_content_range(headers: httpx.Headers, offset: int) -> None:
    """Check a 206 Content-Range starts at the expected resume offset."""
    content_range = headers.get("content-range", "")
    if not content_range:
        return
    try:
        start_part = content_range.strip().split(" ", 1)[1].split("/", 1)[0]
        start = int(start_part.split("-", 1)[0])
    except (IndexError, ValueError):
        return
    if start != offset:
        raise DualStateHubError(f"Server resumed from byte {start}, expected {offset}.")


def _finalize_blob(
    tmp_path: Path,
    dest_path: Path,
    digest: str,
    verify_digest: bool,
) -> None:
    """Verify the complete tmp file digest, then atomically promote it."""
    if verify_digest:
        got, _ = sha256_file(tmp_path)
        if got != digest:
            tmp_path.unlink(missing_ok=True)
            raise DualStateHubError(f"Blob digest mismatch for {digest}: got {got}")
    tmp_path.replace(dest_path)


def _parse_chunk_min_length(headers: httpx.Headers) -> int | None:
    """Read the OCI-Chunk-Min-Length advisory, if present."""
    raw = headers.get("oci-chunk-min-length")
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_upload_range(headers: httpx.Headers) -> int | None:
    """Return the next byte offset from a Range: 0-{last} header, or None."""
    rng = headers.get("range") or headers.get("content-range")
    if not rng:
        return None
    match = re.search(r"(\d+)-(\d+)\s*$", rng)
    if not match:
        return None
    return int(match.group(2)) + 1


class OciClient:
    """Native OCI distribution client using HttpClient."""

    def __init__(self, http: HttpClient, oci_endpoint: str) -> None:
        self.http = http
        self.oci_endpoint = oci_endpoint.rstrip("/")
        self._token_cache: dict[tuple[str, str, str], tuple[str, float]] = {}
        self._token_lock = threading.Lock()

    def _token_key(self, repo_name: str, actions: str) -> tuple[str, str, str]:
        return (self.oci_endpoint, repo_name, actions)

    def get_bearer_token(self, repo_name: str, actions: str = "pull") -> str | None:
        """Return a cached OCI bearer token, exchanging via /v2/ challenge or /token."""
        key = self._token_key(repo_name, actions)
        with self._token_lock:
            cached = self._token_cache.get(key)
            if cached is not None:
                token, expires_at = cached
                if time.time() < expires_at:
                    return token
                del self._token_cache[key]

        probe = self.http.request(
            "GET",
            f"{self.oci_endpoint}/v2/",
            include_auth=False,
            raise_errors=False,
        )
        token_url = f"{self.oci_endpoint}/token"
        params: dict[str, str] = {"scope": f"repository:{repo_name}:{actions}"}

        if probe.status_code == 401:
            www_auth = probe.headers.get("www-authenticate", "").strip()
            if not www_auth.lower().startswith("bearer"):
                # A Basic-only registry has no /token exchange; its /v2 plane
                # accepts the hub token directly as the Bearer credential.
                return self.http.token if self.http.token is not None else None
            challenge = parse_www_authenticate(www_auth)
            if "realm" in challenge:
                token_url = challenge["realm"]
            if "service" in challenge:
                params["service"] = challenge["service"]
        elif probe.status_code >= 400:
            raise_for_status(probe)

        use_auth = self.http.token is not None
        resp = self.http.request(
            "GET",
            token_url,
            params=params,
            include_auth=use_auth,
            raise_errors=True,
        )
        data = resp.json()
        raw_token = cast(str | None, data.get("token") or data.get("access_token"))
        if raw_token is None:
            raise DualStateHubError("OCI token exchange returned no token.")
        token = raw_token

        ttl = _DEFAULT_TOKEN_TTL_SECONDS
        raw_ttl = data.get("expires_in") or data.get("expiresIn")
        if raw_ttl is not None:
            try:
                ttl = float(raw_ttl)
            except (TypeError, ValueError):
                ttl = _DEFAULT_TOKEN_TTL_SECONDS
        expires_at = time.time() + max(0.0, ttl - _TOKEN_SAFETY_MARGIN_SECONDS)
        with self._token_lock:
            self._token_cache[key] = (token, expires_at)
        return token

    def invalidate_bearer_token(self, repo_name: str, actions: str = "pull") -> None:
        """Drop a cached bearer token so the next call re-runs the exchange."""
        with self._token_lock:
            self._token_cache.pop(self._token_key(repo_name, actions), None)

    def _effective_bearer(self, repo_name: str, actions: str, bearer: str | None) -> str | None:
        """Return the latest non-expired cached bearer token if one exists, else bearer."""
        if bearer is None:
            return None
        key = self._token_key(repo_name, actions)
        with self._token_lock:
            cached = self._token_cache.get(key)
            if cached is not None and time.time() < cached[1]:
                return cached[0]
        return bearer

    def _auth_request(
        self,
        method: str,
        url: str,
        repo_name: str,
        actions: str,
        bearer: str | None,
        *,
        headers: dict[str, str] | None = None,
        content: bytes | None = None,
        params: dict[str, str] | None = None,
        follow_redirects: bool = False,
        raise_errors: bool = True,
    ) -> httpx.Response:
        """Bearer-authenticated OCI request with a single 401 refresh retry."""
        active_bearer = self._effective_bearer(repo_name, actions, bearer)
        resp = self.http.request(
            method,
            url,
            headers=headers,
            params=params,
            content=content,
            auth_token=active_bearer,
            include_auth=active_bearer is not None,
            follow_redirects=follow_redirects,
            raise_errors=False,
        )
        if resp.status_code == 401 and active_bearer is not None:
            self.invalidate_bearer_token(repo_name, actions)
            refreshed = self.get_bearer_token(repo_name, actions)
            resp = self.http.request(
                method,
                url,
                headers=headers,
                params=params,
                content=content,
                auth_token=refreshed,
                include_auth=refreshed is not None,
                follow_redirects=follow_redirects,
                raise_errors=raise_errors,
            )
            return resp
        if raise_errors:
            raise_for_status(resp)
        return resp

    def _follow_location(self, resp: httpx.Response, current_url: str) -> str:
        next_loc = resp.headers.get("location")
        if next_loc:
            return self._resolve_location(next_loc)
        return current_url

    def _cancel_upload(
        self,
        upload_url: str,
        bearer: str | None,
        *,
        repo_name: str | None = None,
        actions: str = "pull,push",
    ) -> None:
        active_bearer = (
            self._effective_bearer(repo_name, actions, bearer) if repo_name is not None else bearer
        )
        try:
            self.http.request(
                "DELETE",
                upload_url,
                auth_token=active_bearer,
                include_auth=active_bearer is not None,
                raise_errors=False,
                max_retries=0,
            )
        except Exception:
            pass

    def _recover_upload_offset(
        self,
        upload_url: str,
        repo_name: str,
        actions: str,
        bearer: str | None,
        fh: Any,
    ) -> int | None:
        """Query the upload session offset and seek the local file to resume."""
        resp = self._auth_request("GET", upload_url, repo_name, actions, bearer, raise_errors=False)
        if resp.status_code >= 400:
            return None
        next_offset = _parse_upload_range(resp.headers)
        if next_offset is None:
            return None
        fh.seek(next_offset)
        return next_offset

    def blob_exists(
        self,
        repo_name: str,
        digest: str,
        bearer: str | None,
        *,
        actions: str = "pull",
    ) -> bool:
        """Check whether a blob already exists in the OCI repository."""
        resp = self._auth_request(
            "HEAD",
            f"{self.oci_endpoint}/v2/{repo_name}/blobs/{digest}",
            repo_name,
            actions,
            bearer,
            raise_errors=False,
        )
        if resp.status_code == 200:
            return True
        if resp.status_code == 404:
            return False
        raise_for_status(resp)
        return False

    def _resolve_location(self, location: str) -> str:
        parsed = urlparse(location)
        if parsed.scheme and parsed.netloc:
            return location
        return urljoin(f"{self.oci_endpoint}/", location.lstrip("/"))

    def upload_blob_bytes(
        self,
        repo_name: str,
        data: bytes,
        bearer: str | None,
        *,
        actions: str = "pull,push",
    ) -> tuple[str, int]:
        """Upload an in-memory blob if not already present."""
        digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
        size = len(data)
        if self.blob_exists(repo_name, digest, bearer, actions=actions):
            return digest, size

        start_resp = self._auth_request(
            "POST",
            f"{self.oci_endpoint}/v2/{repo_name}/blobs/uploads/",
            repo_name,
            actions,
            bearer,
        )
        location = start_resp.headers.get("location")
        if not location:
            raise DualStateHubError("OCI upload initiation missing Location header.")
        upload_url = self._resolve_location(location)

        try:
            patch_resp = self._auth_request(
                "PATCH",
                upload_url,
                repo_name,
                actions,
                bearer,
                headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Range": f"0-{max(0, size - 1)}" if size > 0 else "0-0",
                },
                content=data,
            )
            next_loc = patch_resp.headers.get("location")
            if next_loc:
                upload_url = self._resolve_location(next_loc)

            sep = "&" if "?" in upload_url else "?"
            self._auth_request(
                "PUT",
                f"{upload_url}{sep}digest={digest}",
                repo_name,
                actions,
                bearer,
            )
        except BaseException:
            self._cancel_upload(upload_url, bearer, repo_name=repo_name, actions=actions)
            raise

        return digest, size

    def upload_blob_file(
        self,
        repo_name: str,
        file_path: Path,
        bearer: str | None,
        *,
        show_progress: bool | None = None,
        desc: str | None = None,
        actions: str = "pull,push",
    ) -> tuple[str, int]:
        """Upload a file as an OCI blob in 16 MiB-aligned chunks with sha256 dedup."""
        digest, total_size = sha256_file(file_path)
        if self.blob_exists(repo_name, digest, bearer, actions=actions):
            return digest, total_size

        start_resp = self._auth_request(
            "POST",
            f"{self.oci_endpoint}/v2/{repo_name}/blobs/uploads/",
            repo_name,
            actions,
            bearer,
        )
        location = start_resp.headers.get("location")
        if not location:
            raise DualStateHubError("OCI upload initiation missing Location header.")
        upload_url = self._resolve_location(location)

        min_length = _parse_chunk_min_length(start_resp.headers)
        chunk_size = CHUNK_SIZE
        if min_length is not None and min_length > chunk_size:
            chunk_size = ((min_length + CHUNK_SIZE - 1) // CHUNK_SIZE) * CHUNK_SIZE

        disabled = _progress_disabled(show_progress)
        try:
            with (
                file_path.open("rb") as fh,
                tqdm(
                    total=total_size,
                    unit="B",
                    unit_scale=True,
                    desc=desc or file_path.name,
                    disable=disabled,
                ) as pbar,
            ):
                if total_size == 0:
                    patch_resp = self._auth_request(
                        "PATCH",
                        upload_url,
                        repo_name,
                        actions,
                        bearer,
                        headers={
                            "Content-Type": "application/octet-stream",
                            "Content-Range": "0-0",
                        },
                        content=b"",
                    )
                    upload_url = self._follow_location(patch_resp, upload_url)
                else:
                    offset = 0
                    recoveries = 0
                    while offset < total_size:
                        chunk = fh.read(chunk_size)
                        if not chunk:
                            break
                        end = offset + len(chunk) - 1
                        before = offset
                        try:
                            patch_resp = self._auth_request(
                                "PATCH",
                                upload_url,
                                repo_name,
                                actions,
                                bearer,
                                headers={
                                    "Content-Type": "application/octet-stream",
                                    "Content-Range": f"{offset}-{end}",
                                },
                                content=chunk,
                            )
                        except DualStateHubError as exc:
                            if exc.status_code != 416 or recoveries >= 3:
                                raise
                            recoveries += 1
                            recovered = self._recover_upload_offset(
                                upload_url, repo_name, actions, bearer, fh
                            )
                            if recovered is None:
                                raise
                            offset = recovered
                            if offset >= total_size:
                                pbar.update(max(0, total_size - before))
                                break
                            continue
                        recoveries = 0
                        upload_url = self._follow_location(patch_resp, upload_url)
                        offset += len(chunk)
                        pbar.update(offset - before)

            sep = "&" if "?" in upload_url else "?"
            self._auth_request(
                "PUT",
                f"{upload_url}{sep}digest={digest}",
                repo_name,
                actions,
                bearer,
            )
        except BaseException:
            self._cancel_upload(upload_url, bearer, repo_name=repo_name, actions=actions)
            raise

        return digest, total_size

    def push_manifest(
        self,
        repo_name: str,
        repo_type: str,
        reference: str,
        layers: list[dict[str, Any]],
        bearer: str | None,
        *,
        commit_message: str | None = None,
        actions: str = "pull,push",
    ) -> dict[str, Any]:
        """Upload the empty config and push an OCI image manifest to materialize a commit."""
        cfg_digest, cfg_size = self.upload_blob_bytes(
            repo_name, EMPTY_CONFIG_BYTES, bearer, actions=actions
        )

        annotations: dict[str, str] = {"io.dualstatehub.repo_type": repo_type}
        if commit_message:
            annotations["io.dualstatehub.commit"] = commit_message

        manifest: dict[str, Any] = {
            "schemaVersion": 2,
            "mediaType": OCI_MANIFEST_MEDIA_TYPE,
            "artifactType": f"application/vnd.dualstatehub.{repo_type}.v1+json",
            "config": {
                "mediaType": OCI_EMPTY_CONFIG_MEDIA_TYPE,
                "digest": cfg_digest,
                "size": cfg_size,
            },
            "layers": layers,
            "annotations": annotations,
        }

        resp = self._auth_request(
            "PUT",
            f"{self.oci_endpoint}/v2/{repo_name}/manifests/{reference}",
            repo_name,
            actions,
            bearer,
            headers={"Content-Type": OCI_MANIFEST_MEDIA_TYPE},
            content=json.dumps(manifest).encode("utf-8"),
        )
        materialized_sha = resp.headers.get("x-dualstatehub-materialized")
        return {
            "digest": resp.headers.get("docker-content-digest"),
            "sha": materialized_sha,
            "manifest": manifest,
        }

    def fetch_manifest(
        self,
        repo_name: str,
        reference: str,
        bearer: str | None,
        *,
        actions: str = "pull",
    ) -> dict[str, Any]:
        """Fetch an OCI manifest, resolving an image index to a platform manifest."""
        resp = self._auth_request(
            "GET",
            f"{self.oci_endpoint}/v2/{repo_name}/manifests/{reference}",
            repo_name,
            actions,
            bearer,
            headers={"Accept": ACCEPT_MANIFEST},
        )
        payload: dict[str, Any] = resp.json()

        media_type = payload.get("mediaType") or resp.headers.get("content-type", "")
        if "manifests" in payload and (
            OCI_INDEX_MEDIA_TYPE in media_type
            or DOCKER_LIST_MEDIA_TYPE in media_type
            or "layers" not in payload
        ):
            manifests = payload.get("manifests", [])
            if not manifests:
                raise DualStateHubError("OCI index contains no manifest descriptors.")
            selected = _select_platform_descriptor(manifests)
            sub_digest = selected["digest"]
            return self.fetch_manifest(repo_name, sub_digest, bearer, actions=actions)

        return payload

    def download_blob(
        self,
        repo_name: str,
        digest: str,
        dest_path: Path,
        bearer: str | None,
        *,
        expected_size: int | None = None,
        show_progress: bool | None = None,
        desc: str | None = None,
        verify_digest: bool = True,
        force_download: bool = False,
        actions: str = "pull",
    ) -> Path:
        """Download an OCI blob to dest_path, resuming partial files and verifying sha256."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_name(dest_path.name + ".incomplete")

        with locked(dest_path):
            # Fast path: an already complete blob is verified and reused unless forced.
            if not force_download and dest_path.exists() and verify_digest:
                existing_digest, _ = sha256_file(dest_path)
                if existing_digest == digest:
                    return dest_path

            if force_download:
                tmp_path.unlink(missing_ok=True)

            offset = tmp_path.stat().st_size if tmp_path.exists() else 0
            url = f"{self.oci_endpoint}/v2/{repo_name}/blobs/{digest}"
            range_resets = 0
            stream_retries = 0
            refreshed_once = False

            while True:
                headers = {"Range": f"bytes={offset}-"} if offset > 0 else None
                active_bearer = self._effective_bearer(repo_name, actions, bearer)
                redirect_target: str | None = None
                try:
                    with self.http.stream(
                        "GET",
                        url,
                        headers=headers,
                        auth_token=active_bearer,
                        include_auth=active_bearer is not None,
                        follow_redirects=False,
                    ) as resp:
                        if (
                            resp.status_code == 401
                            and active_bearer is not None
                            and not refreshed_once
                        ):
                            refreshed_once = True
                            self.invalidate_bearer_token(repo_name, actions)
                            self.get_bearer_token(repo_name, actions)
                            continue

                        # Follow 307/302 redirect without forwarding the OCI bearer token.
                        if resp.status_code in (301, 302, 303, 307, 308):
                            target_url = resp.headers.get("location")
                            if not target_url:
                                raise DualStateHubError(
                                    "Redirect response missing Location header."
                                )
                            redirect_target = self._resolve_location(target_url)
                        elif resp.status_code == 416:
                            if (
                                expected_size is not None
                                and offset == expected_size
                                and tmp_path.exists()
                            ):
                                _finalize_blob(tmp_path, dest_path, digest, verify_digest)
                                return dest_path
                            if range_resets >= 2:
                                raise DualStateHubError(
                                    f"Server repeatedly returned HTTP 416 for blob {digest}."
                                )
                            range_resets += 1
                            tmp_path.unlink(missing_ok=True)
                            offset = 0
                            continue
                        elif resp.status_code in (200, 206):
                            self._write_response_to_tmp(
                                resp,
                                tmp_path,
                                offset,
                                expected_size=expected_size,
                                show_progress=show_progress,
                                desc=desc or dest_path.name,
                            )
                            _finalize_blob(tmp_path, dest_path, digest, verify_digest)
                            return dest_path
                        else:
                            resp.read()
                            raise_for_status(resp)
                except httpx.TransportError as exc:
                    if stream_retries >= self.http.max_retries or not _is_transient_error(exc):
                        raise
                    stream_retries += 1
                    offset = tmp_path.stat().st_size if tmp_path.exists() else 0
                    time.sleep(_backoff_delay(stream_retries, None))
                    continue

                if redirect_target is not None:
                    self._download_stream_to_file(
                        redirect_target,
                        dest_path,
                        tmp_path,
                        offset,
                        digest,
                        expected_size=expected_size,
                        show_progress=show_progress,
                        desc=desc,
                        verify_digest=verify_digest,
                        include_auth=False,
                    )
                    return dest_path

    def _write_response_to_tmp(
        self,
        resp: httpx.Response,
        tmp_path: Path,
        offset: int,
        *,
        expected_size: int | None,
        show_progress: bool | None,
        desc: str,
    ) -> None:
        """Write a streaming 200 or 206 response into tmp_path."""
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

        disabled = _progress_disabled(show_progress)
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

    def _download_stream_to_file(
        self,
        url: str,
        dest_path: Path,
        tmp_path: Path,
        offset: int,
        digest: str,
        *,
        expected_size: int | None,
        show_progress: bool | None,
        desc: str | None,
        verify_digest: bool,
        include_auth: bool,
    ) -> None:
        """Stream a resolved blob URL to tmp_path, resuming on 416 or mid-stream drops."""
        range_resets = 0
        stream_retries = 0
        while True:
            headers = {"Range": f"bytes={offset}-"} if offset > 0 else None
            try:
                with self.http.stream(
                    "GET", url, headers=headers, include_auth=include_auth
                ) as resp:
                    if resp.status_code == 416:
                        if (
                            expected_size is not None
                            and offset == expected_size
                            and tmp_path.exists()
                        ):
                            _finalize_blob(tmp_path, dest_path, digest, verify_digest)
                            return
                        if range_resets >= 2:
                            raise DualStateHubError(
                                f"Server repeatedly returned HTTP 416 for blob {digest}."
                            )
                        range_resets += 1
                        tmp_path.unlink(missing_ok=True)
                        offset = 0
                        continue

                    if resp.status_code not in (200, 206):
                        resp.read()
                        raise_for_status(resp)

                    self._write_response_to_tmp(
                        resp,
                        tmp_path,
                        offset,
                        expected_size=expected_size,
                        show_progress=show_progress,
                        desc=desc or dest_path.name,
                    )
                    break
            except httpx.TransportError as exc:
                if stream_retries >= self.http.max_retries or not _is_transient_error(exc):
                    raise
                stream_retries += 1
                offset = tmp_path.stat().st_size if tmp_path.exists() else 0
                time.sleep(_backoff_delay(stream_retries, None))
                continue

        _finalize_blob(tmp_path, dest_path, digest, verify_digest)


def _select_platform_descriptor(manifests: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the manifest descriptor matching the current OS/architecture."""
    sys_os = "linux" if platform.system().lower().startswith("linux") else platform.system().lower()
    machine = platform.machine().lower()
    arch_map = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}
    target_arch = arch_map.get(machine, machine)

    for desc in manifests:
        plat = desc.get("platform") or {}
        if plat.get("os") == sys_os and plat.get("architecture") == target_arch:
            return desc
    for desc in manifests:
        plat = desc.get("platform") or {}
        if plat.get("architecture") != "unknown":
            return desc
    return manifests[0]
