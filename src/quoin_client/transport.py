"""Transport protocols, httpx implementations and base-URL handling.

The transport layer knows nothing about operations, retries or plugins: it
sends a prepared request and returns a raw response. TLS verification is
permanently on and redirects are permanently off in the httpx implementations;
there is deliberately no constructor argument that can disable either. Response
bodies are read with a bounded byte limit so a hostile or broken peer cannot
exhaust memory. ``PreparedRequest`` and ``RawResponse`` redact
credential-bearing headers in their reprs.
"""

from __future__ import annotations

import math
import os
import re
import ssl
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

import httpx

from .errors import ConfigurationError, ResponseTooLargeError
from .redaction import SENSITIVE_HEADERS, redact_headers

__all__ = [
    "DEFAULT_KEEPALIVE_EXPIRY",
    "DEFAULT_MAX_CONNECTIONS",
    "DEFAULT_MAX_KEEPALIVE_CONNECTIONS",
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_TIMEOUT",
    "MAX_RESPONSE_BYTES",
    "MAX_TIMEOUT_SECONDS",
    "SENSITIVE_HEADERS",
    "AsyncTransport",
    "HttpxAsyncTransport",
    "HttpxSyncTransport",
    "PreparedRequest",
    "RawResponse",
    "SyncTransport",
    "Timeout",
    "normalize_base_url",
]

#: Hard ceiling for any single timeout value, including per-operation overrides.
MAX_TIMEOUT_SECONDS = 120.0

DEFAULT_MAX_CONNECTIONS = 10
DEFAULT_MAX_KEEPALIVE_CONNECTIONS = 5
DEFAULT_KEEPALIVE_EXPIRY = 30.0

#: Default bound for one response body read by the httpx transports.
DEFAULT_MAX_RESPONSE_BYTES = 10 * 1024 * 1024

#: Hard ceiling for a configured response body bound.
MAX_RESPONSE_BYTES = 64 * 1024 * 1024

#: The /api marker only matches a real path segment: /api-gateway is a
#: deployment prefix, not the unversioned API. The lookahead keeps the match
#: from ending inside a longer segment (e.g. /apis or /api-v2).
_API_PATH_RE = re.compile(r"/api(?:/(?P<version>[^/]+))?(?=/|$)")


@dataclass(frozen=True, slots=True)
class Timeout:
    """Finite connect/read/write/pool timeouts, each bounded by ``MAX_TIMEOUT_SECONDS``.

    There is no "no timeout" option: every value must be a finite positive
    number no greater than :data:`MAX_TIMEOUT_SECONDS`.
    """

    connect: float = 5.0
    read: float = 30.0
    write: float = 10.0
    pool: float = 5.0

    def __post_init__(self) -> None:
        for name in ("connect", "read", "write", "pool"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigurationError(f"timeout.{name} must be a number, got {value!r}")
            if not math.isfinite(value) or value <= 0:
                raise ConfigurationError(
                    f"timeout.{name} must be a finite positive number, got {value!r}"
                )
            if value > MAX_TIMEOUT_SECONDS:
                raise ConfigurationError(
                    f"timeout.{name} must be <= {MAX_TIMEOUT_SECONDS}, got {value!r}"
                )
            object.__setattr__(self, name, float(value))

    def as_httpx(self) -> httpx.Timeout:
        """Convert to the equivalent ``httpx.Timeout``."""
        return httpx.Timeout(
            connect=self.connect,
            read=self.read,
            write=self.write,
            pool=self.pool,
        )


#: Default timeout used when a caller does not supply one.
DEFAULT_TIMEOUT = Timeout()


def _validate_max_response_bytes(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError("max_response_bytes must be an integer")
    if value < 1 or value > MAX_RESPONSE_BYTES:
        raise ConfigurationError(
            f"max_response_bytes must be between 1 and {MAX_RESPONSE_BYTES}, got {value}"
        )
    return value


def _validate_ca_bundle(ca_bundle: str | os.PathLike[str]) -> ssl.SSLContext:
    if not isinstance(ca_bundle, (str, os.PathLike)):
        raise ConfigurationError("ca_bundle must be a path string or os.PathLike")
    path = os.fspath(ca_bundle)
    if not path:
        raise ConfigurationError("ca_bundle path must not be empty")
    if not os.path.isfile(path):
        raise ConfigurationError(f"ca_bundle path does not exist or is not a file: {path!r}")
    try:
        context = ssl.create_default_context(cafile=path)
    except (OSError, ssl.SSLError) as exc:
        raise ConfigurationError(f"ca_bundle could not be loaded: {path!r}") from exc
    context.verify_mode = ssl.CERT_REQUIRED
    context.check_hostname = True
    return context


@dataclass(frozen=True, slots=True)
class PreparedRequest:
    """A fully rendered request, ready for a transport to send."""

    method: str
    url: str
    headers: Mapping[str, str]
    content: bytes | None
    timeout: Timeout

    def redacted_headers(self) -> dict[str, str]:
        """The headers with every credential-bearing value replaced."""
        return redact_headers(self.headers, sensitive=SENSITIVE_HEADERS)

    def __repr__(self) -> str:
        size = len(self.content) if self.content is not None else 0
        return (
            f"PreparedRequest(method={self.method!r}, url={self.url!r},"
            f" headers={self.redacted_headers()!r}, content=<{size} bytes>,"
            f" timeout={self.timeout!r})"
        )


@dataclass(frozen=True, slots=True)
class RawResponse:
    """An HTTP response before any API-specific interpretation."""

    status_code: int
    headers: Mapping[str, str]
    content: bytes
    request_id: str | None

    def __repr__(self) -> str:
        return (
            f"RawResponse(status_code={self.status_code!r},"
            f" headers={redact_headers(self.headers, sensitive=SENSITIVE_HEADERS)!r},"
            f" content=<{len(self.content)} bytes>, request_id={self.request_id!r})"
        )


class SyncTransport(Protocol):
    """Blocking transport used by the synchronous executor."""

    def send(self, request: PreparedRequest) -> RawResponse: ...

    def close(self) -> None: ...


class AsyncTransport(Protocol):
    """Awaitable transport used by the asynchronous executor."""

    async def send(self, request: PreparedRequest) -> RawResponse: ...

    async def aclose(self) -> None: ...


class HttpxSyncTransport:
    """Synchronous transport backed by ``httpx.Client``.

    Connection pooling is enabled; redirects are never followed and TLS
    verification is always on. Cookies are never retained or replayed.

    ``trust_env`` is always ``False`` so proxy/TLS environment variables are
    ignored. Pass ``ca_bundle`` to trust an explicit PEM CA bundle while keeping
    verification enabled; environment variables are still ignored.
    """

    def __init__(
        self,
        *,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        max_keepalive_connections: int = DEFAULT_MAX_KEEPALIVE_CONNECTIONS,
        keepalive_expiry: float = DEFAULT_KEEPALIVE_EXPIRY,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        ca_bundle: str | os.PathLike[str] | None = None,
        httpx_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._max_response_bytes = _validate_max_response_bytes(max_response_bytes)
        verify: bool | ssl.SSLContext = True
        if ca_bundle is not None:
            verify = _validate_ca_bundle(ca_bundle)
        self._client = httpx.Client(
            follow_redirects=False,
            verify=verify,
            trust_env=False,
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
                keepalive_expiry=keepalive_expiry,
            ),
            transport=httpx_transport,
        )

    def send(self, request: PreparedRequest) -> RawResponse:
        http_request = httpx.Request(
            method=request.method,
            url=request.url,
            headers=dict(request.headers),
            content=request.content,
        )
        http_request.extensions["timeout"] = request.timeout.as_httpx().as_dict()
        # No cookies: the client is bearer-only. httpx always keeps a cookie
        # jar, so clear it around every send; a Set-Cookie response can never
        # be replayed on a later request.
        self._client.cookies.clear()
        try:
            response = self._client.send(http_request, stream=True, follow_redirects=False)
            try:
                return _read_response(response, self._max_response_bytes)
            finally:
                response.close()
        finally:
            self._client.cookies.clear()

    def close(self) -> None:
        self._client.close()


class HttpxAsyncTransport:
    """Asynchronous transport backed by ``httpx.AsyncClient``.

    Connection pooling is enabled; redirects are never followed and TLS
    verification is always on. Cookies are never retained or replayed.

    ``trust_env`` is always ``False`` so proxy/TLS environment variables are
    ignored. Pass ``ca_bundle`` to trust an explicit PEM CA bundle while keeping
    verification enabled; environment variables are still ignored.
    """

    def __init__(
        self,
        *,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        max_keepalive_connections: int = DEFAULT_MAX_KEEPALIVE_CONNECTIONS,
        keepalive_expiry: float = DEFAULT_KEEPALIVE_EXPIRY,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        ca_bundle: str | os.PathLike[str] | None = None,
        httpx_async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._max_response_bytes = _validate_max_response_bytes(max_response_bytes)
        verify: bool | ssl.SSLContext = True
        if ca_bundle is not None:
            verify = _validate_ca_bundle(ca_bundle)
        self._client = httpx.AsyncClient(
            follow_redirects=False,
            verify=verify,
            trust_env=False,
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
                keepalive_expiry=keepalive_expiry,
            ),
            transport=httpx_async_transport,
        )

    async def send(self, request: PreparedRequest) -> RawResponse:
        http_request = httpx.Request(
            method=request.method,
            url=request.url,
            headers=dict(request.headers),
            content=request.content,
        )
        http_request.extensions["timeout"] = request.timeout.as_httpx().as_dict()
        self._client.cookies.clear()
        try:
            response = await self._client.send(http_request, stream=True, follow_redirects=False)
            try:
                return await _aread_response(response, self._max_response_bytes)
            finally:
                await response.aclose()
        finally:
            self._client.cookies.clear()

    async def aclose(self) -> None:
        await self._client.aclose()


def normalize_base_url(
    url: str,
    *,
    api_prefix: str = "/api/v1",
    allow_insecure_http: bool = False,
) -> str:
    """Validate and normalize an API base URL to end in ``api_prefix``.

    Only absolute ``https`` URLs are accepted; ``http`` requires the explicit
    ``allow_insecure_http=True`` opt-in. Userinfo, queries, fragments and any
    ``/api/<version>`` other than the prefix's version are rejected, as is the
    bare unversioned ``/api``. A URL without the API path gets the prefix
    appended; any deployment prefix before ``/api/...`` is preserved.
    """
    if not isinstance(api_prefix, str) or not api_prefix.startswith("/"):
        raise ConfigurationError("api_prefix must be an absolute path such as '/api/v1'")
    if api_prefix.startswith("//"):
        raise ConfigurationError("api_prefix must be a path, not a network-path reference")
    if any(char.isspace() or ord(char) < 0x20 or 0x7F <= ord(char) <= 0x9F for char in api_prefix):
        raise ConfigurationError("api_prefix must not contain whitespace or control characters")
    if "?" in api_prefix or "#" in api_prefix:
        raise ConfigurationError("api_prefix must not contain a query or fragment")
    if any(segment in (".", "..") for segment in api_prefix.split("/")):
        raise ConfigurationError("api_prefix must not contain dot segments")
    prefix = api_prefix.rstrip("/")
    if not prefix or prefix == "/":
        raise ConfigurationError("api_prefix must not be empty or '/'")
    if not isinstance(url, str) or not url.strip():
        raise ConfigurationError("base URL must be a non-empty absolute URL")
    if url != url.strip():
        raise ConfigurationError("base URL must not have surrounding whitespace")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ConfigurationError(f"base URL must be absolute http(s), got {url!r}")
    if parts.scheme == "http" and not allow_insecure_http:
        raise ConfigurationError("plain http base URLs require allow_insecure_http=True; use https")
    try:
        _ = parts.port
    except ValueError as exc:
        raise ConfigurationError(f"invalid port in base URL: {url!r}") from exc
    if not parts.hostname:
        raise ConfigurationError(f"base URL has no host: {url!r}")
    if parts.username is not None or parts.password is not None:
        raise ConfigurationError("base URL must not contain userinfo")
    if parts.query or parts.fragment:
        raise ConfigurationError("base URL must not contain a query or fragment")

    path = parts.path.rstrip("/")
    if any(segment == ".." for segment in path.split("/")):
        raise ConfigurationError("base URL path must not contain '..' dot segments")
    if prefix.startswith("/api/"):
        expected_version = prefix[len("/api/") :]
        match = _API_PATH_RE.search(path)
        if match is not None:
            version = match.group("version")
            if version is None:
                raise ConfigurationError(
                    f"base URL targets the unversioned /api; the public API is {prefix}"
                )
            if version != expected_version:
                raise ConfigurationError(
                    f"base URL targets /api/{version}; this client only speaks {prefix}"
                )
            if path != path[: match.end()]:
                raise ConfigurationError(
                    f"base URL must end at {prefix}, not at an API resource path"
                )
            normalized_path = f"{path[: match.start()]}{prefix}"
        elif path:
            normalized_path = f"{path}{prefix}"
        else:
            normalized_path = prefix
    elif path:
        normalized_path = path if path.endswith(prefix) else f"{path}{prefix}"
    else:
        normalized_path = prefix

    return urlunsplit((parts.scheme, parts.netloc, normalized_path, "", ""))


def _raw_response(response: httpx.Response, content: bytes) -> RawResponse:
    return RawResponse(
        status_code=response.status_code,
        headers=dict(response.headers),
        content=content,
        request_id=response.headers.get("x-request-id"),
    )


def _too_large(response: httpx.Response, limit: int) -> ResponseTooLargeError:
    return ResponseTooLargeError(
        f"response body exceeded the {limit}-byte limit",
        status=response.status_code,
        request_id=response.headers.get("x-request-id"),
    )


def _read_response(response: httpx.Response, limit: int) -> RawResponse:
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > limit:
            raise _too_large(response, limit)
        chunks.append(chunk)
    return _raw_response(response, b"".join(chunks))


async def _aread_response(response: httpx.Response, limit: int) -> RawResponse:
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > limit:
            raise _too_large(response, limit)
        chunks.append(chunk)
    return _raw_response(response, b"".join(chunks))
