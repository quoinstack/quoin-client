"""Secret and header redaction helpers.

Configured secret values are removed verbatim (longest first), then credential
headers, URL userinfo, bearer tokens and common token-shaped values are
replaced with ``[REDACTED]``. Hosts can pass additional secrets (for example a
:class:`pydantic.SecretStr` bearer token) without ever putting the raw value in
a message, repr or log line.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "REDACTED",
    "SENSITIVE_HEADERS",
    "Redactor",
    "redact_headers",
    "redact_text",
]

#: Marker that replaces every secret value.
REDACTED = "[REDACTED]"

#: Headers whose values never appear in a repr or redacted mapping.
SENSITIVE_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "idempotency-key",
    }
)

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # URL userinfo (user:password@host) before any token-shape rule.
    (
        re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)([^/\s@]+)@"),
        rf"\1{REDACTED}@",
    ),
    (
        re.compile(r"(?i)\b(proxy-authorization|authorization)\s*[:=]\s*[^\r\n]+"),
        rf"\1: {REDACTED}",
    ),
    (
        re.compile(r"(?i)\b(set-cookie|cookie)\s*[:=]\s*[^\r\n]+"),
        rf"\1: {REDACTED}",
    ),
    (
        re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]+=*"),
        f"Bearer {REDACTED}",
    ),
    # Ecosystem API token prefixes (for example dsp_, dos_, plg_, amp_,
    # mcpapi_, mcpk_) recognized even outside an Authorization header.
    (
        re.compile(r"\b(?:mcpapi|mcpk|dsp|dos|plg|amp)_[A-Za-z0-9_-]{8,}"),
        REDACTED,
    ),
    (
        re.compile(
            r"(?i)\b(access[_-]?token|api[_-]?key|password|passwd|refresh[_-]?token|secret|token)"
            r"\s*[:=]\s*[^\s,;&]+"
        ),
        rf"\1={REDACTED}",
    ),
    (
        re.compile(r"\b(?:gh[pousr]|glpat|xox[abprs]|sk|pk)_[A-Za-z0-9_\-]{16,}\b"),
        REDACTED,
    ),
)


def _secret_text(secret: object) -> str:
    get_secret = getattr(secret, "get_secret_value", None)
    if callable(get_secret):
        raw = get_secret()
        return raw if isinstance(raw, str) else str(raw)
    return str(secret)


def redact_headers(
    headers: Mapping[str, str],
    *,
    sensitive: Iterable[str] | None = None,
) -> dict[str, str]:
    """Return ``headers`` with credential-bearing values replaced."""
    names = SENSITIVE_HEADERS if sensitive is None else frozenset(n.lower() for n in sensitive)
    return {name: REDACTED if name.lower() in names else value for name, value in headers.items()}


def redact_text(text: str, *, secrets: Iterable[object] = ()) -> str:
    """Return ``text`` with configured secrets and token shapes replaced."""
    return Redactor(secrets).redact(text)


class Redactor:
    """Reusable configured secret scrubber."""

    __slots__ = ("_patterns", "_secrets")

    def __init__(
        self,
        secrets: Iterable[object] = (),
        *,
        patterns: Iterable[tuple[re.Pattern[str], str]] | None = None,
    ) -> None:
        values: set[str] = set()
        for secret in secrets:
            raw = _secret_text(secret)
            if raw:
                values.add(raw)
        self._secrets: tuple[str, ...] = tuple(sorted(values, key=len, reverse=True))
        self._patterns: tuple[tuple[re.Pattern[str], str], ...] = (
            _PATTERNS if patterns is None else tuple(patterns)
        )

    @property
    def secrets(self) -> tuple[str, ...]:
        """The configured secret values (for merging, never for rendering)."""
        return self._secrets

    def merged_with(self, other: Redactor) -> Redactor:
        """A redactor that scrubs the secrets and patterns of both."""
        combined = Redactor()
        seeds = (*self._secrets, *other._secrets)
        combined._secrets = tuple(sorted(set(seeds), key=len, reverse=True))
        patterns: list[tuple[re.Pattern[str], str]] = []
        for pattern in (*self._patterns, *other._patterns):
            if pattern not in patterns:
                patterns.append(pattern)
        combined._patterns = tuple(patterns)
        return combined

    def redact(self, text: str) -> str:
        """Return ``text`` with configured secrets and token-like values removed."""
        result = text
        for secret in self._secrets:
            result = result.replace(secret, REDACTED)
        for pattern, replacement in self._patterns:
            result = pattern.sub(replacement, result)
        return result

    def redact_headers(self, headers: Mapping[str, str]) -> dict[str, str]:
        """Return headers with sensitive values replaced."""
        return redact_headers(headers)

    def redact_data(self, value: Any) -> Any:
        """Recursively redact strings inside JSON-like values."""
        if isinstance(value, str):
            return self.redact(value)
        if isinstance(value, Mapping):
            return {key: self.redact_data(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.redact_data(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_data(item) for item in value)
        return value
