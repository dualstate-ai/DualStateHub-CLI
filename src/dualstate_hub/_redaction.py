"""Credential redaction for training configuration, metrics, and logs.

Redaction combines two independent signals: credential-like key names (including
camelCase and plural forms) and credential-shaped values (provider token prefixes,
private keys, JWTs, auth headers, secret-bearing URLs, and conservative
high-entropy strings). Model and training parameters that merely mention tokens
(``image_token_index``, ``max_new_tokens``, ``tokenizer_class``, ...) and numeric
token metrics (``mean_token_accuracy``, ``token_entropy``, ...) are kept.
"""

from __future__ import annotations

import base64
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from typing import Any

REDACTED = "<REDACTED>"

_SECRET_KEY_MARKERS = (
    "secret",
    "password",
    "passwd",
    "passphrase",
    "passcode",
    "credential",
    "authorization",
    "private_key",
    "privatekey",
    "api_key",
    "apikey",
    "access_key",
    "accesskey",
    "auth_key",
    "authkey",
    "signing_key",
    "signingkey",
    "encryption_key",
    "encryptionkey",
    "master_key",
    "masterkey",
    "client_key",
    "clientsecret",
    "service_key",
    "session_key",
    "ssh_key",
    "sshkey",
    "tls_key",
    "tlskey",
    "license_key",
    "jwt_key",
    "hmac_key",
    "connection_string",
    "connection_url",
    "database_url",
    "database_uri",
    "webhook_secret",
    "webhook_url",
    "bearer",
    "cookie",
    "auth_header",
    "basic_auth",
    "redis_url",
    "postgres_url",
    "postgresql_url",
    "mongo_uri",
    "mongodb_uri",
    "mysql_url",
    "broker_url",
    "service_account_key",
    "storage_key",
    "deploy_key",
    "wandb_key",
    "kaggle_key",
    "db_pass",
    "db_pwd",
    "accesstoken",
    "authtoken",
    "hubtoken",
    "hftoken",
    "apitoken",
    "refreshtoken",
    "sessiontoken",
    "oauthtoken",
)
_SECRET_KEY_SEGMENTS = frozenset({"dsn", "creds"})
_ROLE_TOKEN_SEGMENTS = frozenset({"user", "assistant", "system", "context", "target", "source"})
_SECRET_TOKEN_CONTEXTS = frozenset(
    {
        "auth",
        "authentication",
        "access",
        "refresh",
        "api",
        "hf",
        "huggingface",
        "hub",
        "bearer",
        "session",
        "oauth",
        "oauth2",
        "auth2",
        "oidc",
        "google",
        "firebase",
        "cognito",
        "wandb",
        "trackio",
        "github",
        "gitlab",
        "openai",
        "anthropic",
        "aws",
        "azure",
        "gcp",
        "slack",
        "discord",
        "secret",
        "private",
        "personal",
        "pat",
        "client",
        "service",
        "security",
        "jwt",
        "sas",
        "csrf",
        "xsrf",
        "webhook",
        "deploy",
        "admin",
        "proxy",
        "download",
        "upload",
        "sync",
        "connection",
        "remember",
        "reset",
        "verification",
        "invite",
        "magic",
        "consumer",
        "merchant",
        "password",
        "passwd",
        "credential",
        "creds",
        "signing",
        "encryption",
        "master",
        "ssh",
        "tls",
    }
)
_TOKEN_STRUCTURAL_SEGMENTS = frozenset(
    {
        "id",
        "ids",
        "idx",
        "index",
        "indexes",
        "indices",
        "offset",
        "offsets",
        "embed",
        "embedding",
        "embeddings",
        "dim",
        "dims",
        "size",
        "sizes",
        "length",
        "lengths",
        "len",
        "num",
        "number",
        "count",
        "counts",
        "max",
        "min",
        "avg",
        "average",
        "mean",
        "total",
        "sum",
        "type",
        "types",
        "dtype",
        "dropout",
        "bias",
        "loss",
        "fraction",
        "rate",
        "ratio",
        "per",
        "second",
        "step",
        "steps",
        "batch",
        "chunk",
        "classification",
        "pipeline",
        "class",
        "special",
        "additional",
        "suppress",
        "begin",
        "forced",
        "mask",
        "pad",
        "padding",
        "bos",
        "eos",
        "unk",
        "sep",
        "cls",
        "decoder",
        "start",
        "end",
        "stop",
        "control",
        "placeholder",
        "indicator",
        "delay",
        "lookahead",
        "atoms",
        "soft",
        "latent",
        "seen",
        "across",
        "devices",
        "ignore",
        "router",
        "register",
        "image",
        "video",
        "audio",
        "vision",
        "text",
        "modality",
        "frame",
        "document",
        "question",
        "answer",
        "timestamp",
        "blank",
        "codebook",
        "low",
        "res",
        "input",
        "output",
        "prompt",
        "completion",
        "accuracy",
        "entropy",
        "healing",
        "penalty",
        "reward",
        "rewards",
        "score",
        "scores",
        "level",
        "logp",
        "logps",
        "logprob",
        "logprobs",
        "generated",
        "cached",
        "reasoning",
        "thinking",
        "masked",
        "dropped",
        "effective",
        "valid",
        "vocab",
        "eval",
        "train",
    }
)

_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
        r"(?:[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
        r"|(?:\r?\n(?=[ \t]*(?:\r?\n|\Z))"
        r"|\r?\n(?:[A-Za-z][A-Za-z0-9-]*:[^\r\n]*|[A-Za-z0-9+/=]+)"
        r"[ \t]*(?=\r?\n|\Z))*)"
    ),
    re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"(?<![A-Za-z0-9_])api_org_[A-Za-z0-9]{20,}"),
    re.compile(
        r"(?<![A-Za-z0-9_])dshub_(?!train_upload_|checkpoint_|experiment_|run_)"
        r"[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"
    ),
    re.compile(
        r"(?<![A-Za-z0-9_])sk-"
        r"(?:(?:proj|svcacct|admin|org|ant|live|test)-[A-Za-z0-9_-]{20,}"
        r"|[A-Za-z0-9]{20,})(?![A-Za-z0-9_-])"
    ),
    re.compile(r"(?<![A-Za-z0-9_])(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"),
    re.compile(r"(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_])gl(?:pat|dt|rt|oas|ft)-[A-Za-z0-9_-]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_])(?:npm_[A-Za-z0-9]{20,}|pypi-[A-Za-z0-9_-]{20,})"),
    re.compile(r"\b(?:A3T[A-Z0-9]|AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"(?<![A-Za-z0-9_])ya29\.[A-Za-z0-9_-]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_])wandb_v1_[A-Za-z0-9_-]{10,}"),
    re.compile(r"(?<![A-Za-z0-9_])(?:xox[baprs]-|xapp-)[A-Za-z0-9-]{10,}"),
    re.compile(r"(?<![A-Za-z0-9_])xoxe\.[A-Za-z0-9-]{10,}"),
    re.compile(r"https://hooks\.slack\.com/(?:services|workflows|triggers)/[A-Za-z0-9+/]{20,}"),
    re.compile(
        r"https://(?:(?:ptb|canary)\.)?discord(?:app)?\.com/api/webhooks/"
        r"\d+/[A-Za-z0-9_-]+"
    ),
    re.compile(r"(?<![A-Za-z0-9_])eyJ[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_-]{10,}){2,4}"),
    re.compile(
        r"(?i)\bauthorization\s*[:=]\s*['\"]?(?:bearer|basic|token|digest)\s+[^\s'\",;)}\]]+"
    ),
    re.compile(
        r"(?i:\bbearer)\s+"
        r"(?=[A-Za-z0-9._~+/=-]*[0-9._~+/-]"
        r"|[A-Za-z0-9._~+/=-]*(?:[a-z][A-Z]|[A-Z]{2}[a-z]))"
        r"[A-Za-z0-9._~+/=-]{10,}"
    ),
    re.compile(
        r"(?i)\bbasic\s+(?=[A-Za-z0-9+/=]{8,})(?=[A-Za-z0-9+/=]*[0-9+/=])[A-Za-z0-9+/=]{8,}"
    ),
    re.compile(r"(?i)\b(?:x-api-key|x-auth-token|api-key)\s*[:=]\s*['\"]?[^\s'\",;)}\]]+"),
    re.compile(
        r"(?i)[?&](?:access_token|auth_token|id_token|refresh_token|session_token|api_key"
        r"|apikey|token|secret|client_secret|password|passwd|private_token"
        r"|x-amz-signature|x-amz-security-token|x-amz-credential|x-goog-signature"
        r"|x-goog-credential|key|sig|signature)=[^&#\s'\"<>)\]},;]+"
    ),
    re.compile(r"://[^/\s:@]*:[^\s/]+@"),
)
_HIGH_ENTROPY_CANDIDATE_RE = re.compile(r"[A-Za-z0-9+=_-]{32,}")
_HIGH_ENTROPY_BASE64_RE = re.compile(r"[A-Za-z0-9+/]{38,}={0,2}")
_HEX_RE = re.compile(r"[0-9a-fA-F]{32,}")
_UUID_RE = re.compile(r"(?i)[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_NUMERIC_RE = re.compile(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_HIGH_ENTROPY_THRESHOLD = 4.5
_LOG_KV_RE = re.compile(
    r"""
    (?<![A-Za-z0-9_])
    (?P<key>[A-Za-z_][A-Za-z0-9_.\-]{0,79})
    ['"]?
    \s*(?P<sep>[:=])\s*
    (?:
        (?P<quote>['"])(?P<qvalue>[^'"\r\n]+)(?P=quote)
        |
        (?P<value>[^\s'",;)}\]]+)
    )
    """,
    re.VERBOSE,
)


def _normalize_key(key: str) -> str:
    folded = unicodedata.normalize("NFKD", key).encode("ascii", "ignore").decode("ascii")
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", folded)
    spaced = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", spaced)
    return re.sub(r"[^a-z0-9]+", "_", spaced.lower()).strip("_")


def _key_has_strong_signal(key: str) -> bool:
    normalized = _normalize_key(key)
    segments = normalized.split("_")
    if any(marker in normalized for marker in _SECRET_KEY_MARKERS):
        return True
    if any(segment in _SECRET_KEY_SEGMENTS for segment in segments):
        return True
    for left, right in zip(segments, segments[1:], strict=False):
        if left == "id" and right in ("token", "tokens"):
            return True
        if left == "end" and right == "user" and ("token" in segments or "tokens" in segments):
            return True
    if "token" in segments or "tokens" in segments:
        if any(segment in _SECRET_TOKEN_CONTEXTS for segment in segments):
            return True
    return False


def _is_fail_closed_token_key(key: str) -> bool:
    normalized = _normalize_key(key)
    segments = normalized.split("_")
    if "token" not in segments and "tokens" not in segments:
        return False
    if _key_has_strong_signal(key):
        return False
    if any(segment in _TOKEN_STRUCTURAL_SEGMENTS for segment in segments):
        return False
    return True


def _is_secret_key(key: str) -> bool:
    normalized = _normalize_key(key)
    segments = normalized.split("_")
    if _key_has_strong_signal(key):
        return True
    if "token" not in segments and "tokens" not in segments:
        return False
    if any(segment in _TOKEN_STRUCTURAL_SEGMENTS for segment in segments):
        return False
    if any(segment in _ROLE_TOKEN_SEGMENTS for segment in segments):
        # ``user_tokens`` / ``system_tokens`` are chat/prompt counts, while
        # ``user_token`` / ``end_user_token`` name a credential.
        return "token" in segments
    return True


def _shannon_entropy(text: str) -> float:
    counts = Counter(text)
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _is_benign_base64_json(candidate: str) -> bool:
    if len(candidate) % 4 != 0:
        return False
    try:
        raw = base64.b64decode(candidate.encode("ascii"), validate=True)
        text = raw.decode("utf-8")
    except Exception:  # noqa: BLE001
        return False
    stripped = text.lstrip()
    if not stripped or stripped[0] not in "{[":
        return False
    try:
        parsed = json.loads(text)
    except ValueError:
        return False
    return bool(redact_secrets(parsed) == parsed)


def _looks_like_high_entropy(candidate: str) -> bool:
    if len(candidate) < 32:
        return False
    plain = _HIGH_ENTROPY_CANDIDATE_RE.fullmatch(candidate) is not None
    if not plain:
        if candidate.startswith("/") or not _HIGH_ENTROPY_BASE64_RE.fullmatch(candidate):
            return False
    if _HEX_RE.fullmatch(candidate) or _UUID_RE.fullmatch(candidate):
        return False
    classes = sum(
        (
            any(char.islower() for char in candidate),
            any(char.isupper() for char in candidate),
            any(char.isdigit() for char in candidate),
            any(not char.isalnum() for char in candidate),
        )
    )
    if classes < 3:
        return False
    if _is_benign_base64_json(candidate):
        return False
    return _shannon_entropy(candidate) >= _HIGH_ENTROPY_THRESHOLD


def _match_value(match: re.Match[str]) -> tuple[str, str]:
    if match.group("quote"):
        return match.group("qvalue"), "qvalue"
    return match.group("value"), "value"


def _redact_log_kv(match: re.Match[str]) -> str:
    key = match.group("key")
    value, group_name = _match_value(match)
    if value is None or value == REDACTED or not _is_secret_key(key):
        return match.group(0)
    if _is_fail_closed_token_key(key) and _NUMERIC_RE.fullmatch(value):
        return match.group(0)
    body = match.group(0)
    start = match.start(group_name) - match.start()
    end = match.end(group_name) - match.start()
    return body[:start] + REDACTED + body[end:]


def _has_log_credentials(text: str) -> bool:
    for match in _LOG_KV_RE.finditer(text):
        key = match.group("key")
        value, _ = _match_value(match)
        if value is None or value == REDACTED or not _is_secret_key(key):
            continue
        if _is_fail_closed_token_key(key) and _NUMERIC_RE.fullmatch(value):
            continue
        if match.group("sep") == ":":
            line_start = text.rfind("\n", 0, match.start()) + 1
            at_line_start = text[line_start : match.start()].strip() == ""
            quoted_key = match.start() > 0 and text[match.start() - 1] == '"'
            if not at_line_start and not quoted_key:
                continue
        return True
    return False


def _looks_like_secret_value(value: str) -> bool:
    if not value or value == REDACTED:
        return False
    if any(pattern.search(value) for pattern in _SECRET_VALUE_PATTERNS):
        return True
    if _has_log_credentials(value):
        return True
    candidate = value.strip().strip("'\"")
    return _looks_like_high_entropy(candidate)


def redact_text(text: str) -> str:
    """Replace credential-shaped substrings in free-form text with ``<REDACTED>``."""
    redacted = text
    for pattern in _SECRET_VALUE_PATTERNS:
        redacted = pattern.sub(REDACTED, redacted)
    return _LOG_KV_RE.sub(_redact_log_kv, redacted)


def _redact_string(value: str) -> str:
    return REDACTED if _looks_like_secret_value(value) else value


def _redact_bytes(value: bytes | bytearray) -> Any:
    text = bytes(value).decode("utf-8", errors="replace")
    if _looks_like_secret_value(text):
        return REDACTED
    return value


def _redact_object(value: Any) -> Any:
    if isinstance(value, (type(None), bool, int, float)):
        return value
    try:
        text = str(value)
    except Exception:  # noqa: BLE001
        return REDACTED
    if _looks_like_secret_value(text):
        return REDACTED
    return value


def redact_secrets(value: Any) -> Any:
    """Recursively replace secret-like keys and credential-shaped values."""
    if isinstance(value, Mapping):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            raw_key = str(key)
            key_str = REDACTED if _looks_like_secret_value(raw_key) else raw_key
            if _is_secret_key(raw_key):
                if item is None:
                    redacted[key_str] = None
                elif _is_fail_closed_token_key(raw_key) and isinstance(item, (bool, int, float)):
                    redacted[key_str] = item
                else:
                    redacted[key_str] = REDACTED
                continue
            if isinstance(item, str):
                redacted[key_str] = _redact_string(item)
            elif isinstance(item, (bytes, bytearray)):
                redacted[key_str] = _redact_bytes(item)
            elif isinstance(item, (type(None), bool, int, float)):
                redacted[key_str] = item
            elif isinstance(item, Mapping) or isinstance(item, (list, tuple, set, frozenset)):
                redacted[key_str] = redact_secrets(item)
            else:
                redacted[key_str] = _redact_object(item)
        return redacted
    if isinstance(value, (bytes, bytearray)):
        return _redact_bytes(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        items: list[Any] = []
        for item in value:
            if isinstance(item, str):
                items.append(_redact_string(item))
            elif isinstance(item, (bytes, bytearray)):
                items.append(_redact_bytes(item))
            elif isinstance(item, (type(None), bool, int, float)):
                items.append(item)
            elif isinstance(item, Mapping) or isinstance(item, (list, tuple, set, frozenset)):
                items.append(redact_secrets(item))
            else:
                items.append(_redact_object(item))
        return items
    if isinstance(value, str):
        return _redact_string(value)
    return _redact_object(value)
