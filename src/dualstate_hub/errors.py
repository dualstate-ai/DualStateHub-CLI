"""Exception hierarchy and HTTP error mapping for DualState Hub."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx


class DualStateHubError(Exception):
    """Base exception for all DualState Hub client errors."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response: httpx.Response | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = response


class AuthError(DualStateHubError):
    """Raised when authentication fails or credentials are missing or invalid."""


class RepositoryNotFoundError(DualStateHubError):
    """Raised when a requested repository cannot be found."""


class EntryNotFoundError(DualStateHubError):
    """Raised when a requested path or revision entry does not exist in a repository."""


class GatedRepoError(DualStateHubError):
    """Raised when access to a gated repository is denied."""


class DisabledRepoError(DualStateHubError):
    """Raised when access to a repository is disabled due to moderation or takedown."""


class AnonymousDownloadError(DualStateHubError):
    """Raised when anonymous download is not permitted for a repository."""


class QuotaExceededError(DualStateHubError):
    """Raised when a plan usage quota blocks an operation."""

    def __init__(
        self,
        message: str,
        *,
        resource: str | None = None,
        period: str | None = None,
        reset_at: str | None = None,
        status_code: int | None = None,
        response: httpx.Response | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, response=response)
        self.resource = resource
        self.period = period
        self.reset_at = reset_at


class RateLimitError(DualStateHubError):
    """Raised when the server responds with HTTP 429 Too Many Requests."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        status_code: int | None = 429,
        response: httpx.Response | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, response=response)
        self.retry_after = retry_after


class ConflictError(DualStateHubError):
    """Raised on HTTP 409 conflicts such as existing repository, tag, or commit conflict."""


class ValidationError(DualStateHubError):
    """Raised on HTTP 422 validation errors."""


class TrainingRunNotFound(RepositoryNotFoundError):
    """Raised when a requested training run does not exist."""


class CheckpointManifestError(ValidationError):
    """Raised when a checkpoint label or upload manifest is refused."""


class UnsupportedFeatureError(DualStateHubError):
    """Raised on HTTP 501 when a feature is not supported by the hub."""


class OfflineError(DualStateHubError):
    """Raised when a network request is attempted while DS_HUB_OFFLINE is enabled."""


def extract_error_message(response: httpx.Response) -> str:
    """Extract a human-readable message from registry or OCI error JSON envelopes."""
    header_msg = (response.headers.get("x-error-message") or "").strip()
    try:
        payload: Any = response.json()
    except Exception:
        text = response.text.strip()
        return text or header_msg or f"HTTP {response.status_code}"

    if isinstance(payload, dict):
        if "error" in payload and payload["error"]:
            return str(payload["error"])
        if "detail" in payload and payload["detail"]:
            detail = payload["detail"]
            if isinstance(detail, dict):
                extracted = detail.get("disabledReason") or detail.get("message") or header_msg
                if extracted:
                    return str(extracted)
            else:
                return str(detail)
        if "message" in payload and payload["message"]:
            return str(payload["message"])
        if "disabledReason" in payload and payload["disabledReason"]:
            return str(payload["disabledReason"])
        errors = payload.get("errors")
        if isinstance(errors, list) and errors:
            parts: list[str] = []
            for err in errors:
                if isinstance(err, dict):
                    code = err.get("code")
                    msg = err.get("message") or err.get("detail")
                    if code and msg:
                        parts.append(f"{code}: {msg}")
                    elif msg:
                        parts.append(str(msg))
                    elif code:
                        parts.append(str(code))
                else:
                    parts.append(str(err))
            if parts:
                return "; ".join(parts)
    if header_msg:
        return header_msg
    return f"HTTP {response.status_code}"


def parse_retry_after(value: str | None) -> float | None:
    """Parse a Retry-After header as delay-seconds or an RFC 9110 HTTP-date."""
    if not value:
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        pass
    else:
        if not math.isfinite(seconds):
            return None
        return max(0.0, seconds)

    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = (dt - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, delta)


def raise_for_status(response: httpx.Response) -> None:
    """Map HTTP error responses from registry, hub, or OCI planes to client exceptions."""
    if response.status_code < 400:
        return

    status = response.status_code
    message = extract_error_message(response)
    headers = response.headers
    error_code = (headers.get("x-error-code") or "").strip()
    error_message = (headers.get("x-error-message") or "").strip() or None

    if status in (401, 403):
        if error_code == "GatedRepo":
            raise GatedRepoError(error_message or message, status_code=status, response=response)
        if error_code == "DisabledRepo" or error_message == "Access to this resource is disabled.":
            raise DisabledRepoError(
                message or error_message or f"HTTP {status}",
                status_code=status,
                response=response,
            )

    if status == 401:
        raise AuthError(message, status_code=status, response=response)

    if status == 403:
        resource = headers.get("x-usage-resource")
        if resource:
            raise QuotaExceededError(
                message,
                resource=resource,
                period=headers.get("x-usage-period"),
                reset_at=headers.get("x-usage-reset-at"),
                status_code=status,
                response=response,
            )
        lowered = message.lower()
        if "anonymous" in lowered:
            raise AnonymousDownloadError(message, status_code=status, response=response)
        if "gated" in lowered:
            raise GatedRepoError(message, status_code=status, response=response)
        raise AuthError(message, status_code=status, response=response)

    if status == 404:
        error_code = headers.get("x-error-code")
        if error_code == "EntryNotFound":
            raise EntryNotFoundError(message, status_code=status, response=response)
        raise RepositoryNotFoundError(message, status_code=status, response=response)

    if status == 409:
        raise ConflictError(message, status_code=status, response=response)

    if status == 422:
        raise ValidationError(message, status_code=status, response=response)

    if status == 429:
        retry_after = parse_retry_after(headers.get("retry-after"))
        raise RateLimitError(
            message, retry_after=retry_after, status_code=status, response=response
        )

    if status == 501:
        raise UnsupportedFeatureError(message, status_code=status, response=response)

    raise DualStateHubError(message, status_code=status, response=response)
