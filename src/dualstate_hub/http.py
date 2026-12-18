"""Shared HTTP transport wrapper with retry, offline guard, and warning handling."""

from __future__ import annotations

import random
import time
import warnings
from collections.abc import Callable
from typing import Any

import httpx

from dualstate_hub._version import __version__
from dualstate_hub.errors import OfflineError, parse_retry_after, raise_for_status

_RETRYABLE_METHODS = frozenset({"GET", "HEAD", "PUT", "DELETE", "PATCH"})
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_MAX_BACKOFF_SECONDS = 30.0

DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=120.0, pool=10.0)

_TRANSIENT_ERRORS = (
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    httpx.RemoteProtocolError,
    httpx.ConnectError,
)


def _is_transient_error(exc: Exception) -> bool:
    return isinstance(exc, _TRANSIENT_ERRORS)


def _retry_after_seconds(response: httpx.Response | None) -> float | None:
    if response is None:
        return None
    return parse_retry_after(response.headers.get("retry-after"))


def _backoff_delay(attempt: int, response: httpx.Response | None) -> float:
    """Exponential backoff with full jitter, honoring Retry-After on 429/503."""
    if response is not None and response.status_code in (429, 503):
        retry_after = _retry_after_seconds(response)
        if retry_after is not None:
            return min(retry_after, 60.0)
    base = min(_MAX_BACKOFF_SECONDS, 1.0 * (2**attempt))
    return random.uniform(0.0, base)


class _RetryingStream:
    """Context manager that retries stream connection open on transient failures."""

    def __init__(
        self,
        client: httpx.Client,
        method: str,
        url: str,
        headers: dict[str, str],
        max_retries: int,
        *,
        follow_redirects: bool = True,
        on_warning: Callable[[str], None] | None = None,
    ) -> None:
        self._client = client
        self._method = method
        self._url = url
        self._headers = headers
        self._max_retries = max_retries
        self._follow_redirects = follow_redirects
        self._on_warning = on_warning
        self._cm: Any = None

    def __enter__(self) -> httpx.Response:
        attempt = 0
        while True:
            try:
                cm = self._client.stream(
                    self._method,
                    self._url,
                    headers=self._headers,
                    follow_redirects=self._follow_redirects,
                )
                response = cm.__enter__()
            except httpx.TransportError as exc:
                if attempt >= self._max_retries or not _is_transient_error(exc):
                    raise
                attempt += 1
                time.sleep(_backoff_delay(attempt, None))
                continue

            sub_warning = response.headers.get("x-subscription-warning")
            if sub_warning and self._on_warning is not None:
                self._on_warning(sub_warning)

            if response.status_code in _RETRYABLE_STATUS and attempt < self._max_retries:
                cm.__exit__(None, None, None)
                attempt += 1
                time.sleep(_backoff_delay(attempt, response))
                continue

            self._cm = cm
            return response

    def __exit__(self, *args: object) -> None:
        if self._cm is not None:
            self._cm.__exit__(*args)


class HttpClient:
    """Thin wrapper around httpx.Client for DualState Hub planes."""

    def __init__(
        self,
        *,
        token: str | None = None,
        offline: bool = False,
        timeout: float | httpx.Timeout | None = DEFAULT_TIMEOUT,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
        warning_handler: Callable[[str], None] | None = None,
    ) -> None:
        self.token = token
        self.offline = offline
        self.max_retries = max_retries
        self.warning_handler = warning_handler
        self._client = httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _emit_subscription_warning(self, message: str) -> None:
        if self.warning_handler is not None:
            self.warning_handler(message)
        else:
            warnings.warn(message, UserWarning, stacklevel=3)

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | list[tuple[str, Any]] | None = None,
        json: Any = None,
        content: bytes | None = None,
        auth_token: str | None = None,
        include_auth: bool = True,
        follow_redirects: bool = True,
        raise_errors: bool = True,
        max_retries: int | None = None,
    ) -> httpx.Response:
        """Send an HTTP request, retrying transient failures and surfacing warnings."""
        if self.offline:
            raise OfflineError(f"Cannot perform {method} {url} while DS_HUB_OFFLINE is enabled.")

        req_headers: dict[str, str] = {"User-Agent": f"dualstate-hub/{__version__}"}
        effective_token = auth_token if auth_token is not None else self.token
        if include_auth and effective_token:
            req_headers["Authorization"] = f"Bearer {effective_token}"
        if headers:
            req_headers.update(headers)

        retryable = method.upper() in _RETRYABLE_METHODS
        retries = self.max_retries if max_retries is None else max_retries
        attempt = 0
        while True:
            try:
                response = self._client.request(
                    method,
                    url,
                    headers=req_headers,
                    params=params,
                    json=json,
                    content=content,
                    follow_redirects=follow_redirects,
                )
            except httpx.TransportError as exc:
                if attempt >= retries or not retryable or not _is_transient_error(exc):
                    raise
                attempt += 1
                time.sleep(_backoff_delay(attempt, None))
                continue

            sub_warning = response.headers.get("x-subscription-warning")
            if sub_warning:
                self._emit_subscription_warning(sub_warning)

            if retryable and response.status_code in _RETRYABLE_STATUS and attempt < retries:
                attempt += 1
                time.sleep(_backoff_delay(attempt, response))
                continue

            if raise_errors:
                raise_for_status(response)
            return response

    def stream(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        auth_token: str | None = None,
        include_auth: bool = True,
        follow_redirects: bool = True,
    ) -> _RetryingStream:
        """Open a streaming HTTP response with connection retry, checking offline mode."""
        if self.offline:
            raise OfflineError(f"Cannot perform {method} {url} while DS_HUB_OFFLINE is enabled.")

        req_headers: dict[str, str] = {"User-Agent": f"dualstate-hub/{__version__}"}
        effective_token = auth_token if auth_token is not None else self.token
        if include_auth and effective_token:
            req_headers["Authorization"] = f"Bearer {effective_token}"
        if headers:
            req_headers.update(headers)

        return _RetryingStream(
            self._client,
            method,
            url,
            req_headers,
            self.max_retries,
            follow_redirects=follow_redirects,
            on_warning=self._emit_subscription_warning,
        )
