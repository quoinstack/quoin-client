"""Protected URL guard: origin pinning and private-network blocking.

Every request must stay on the origin of the configured base URL. Loopback,
link-local (including cloud metadata addresses), private, reserved, multicast
and unspecified addresses are rejected explicitly unless the caller explicitly
allows a private network. Literal non-public addresses, blocked local hostnames
and non-canonical numeric IPv4 forms are refused without a lookup; any other
hostname is resolved and every A/AAAA answer must be public, failing closed
when resolution fails or returns no addresses.

Resolved public hostnames are cached for ``cache_ttl`` seconds (default 300,
``0`` disables caching) so a request burst does not repeat DNS on every call.
The async request hook uses an optional ``async_resolver`` or offloads the sync
resolver to a worker thread with ``asyncio.to_thread`` so it never blocks the
event loop. When ``async_resolver`` is supplied the constructor runs only the
static hostname precheck and defers DNS resolution to request time (the async
path uses ``async_resolver``; a sync path uses ``resolver`` when given, falling
back to the default resolver).

Residual risk: validation happens before httpx connects, so a malicious
resolver could return a public address during validation and a private one at
connect time (DNS rebinding). Caching validates the hostname, not the socket;
the origin pin plus explicit literal rejection bounds the exposure.
"""

from __future__ import annotations

import asyncio
import ipaddress
import math
import re
import socket
import threading
import time
from collections.abc import Awaitable, Callable, Iterable
from urllib.parse import SplitResult, urlsplit

from ...errors import ConfigurationError
from ..base import Plugin, PluginSlot, RequestContext

__all__ = ["UrlGuardPlugin"]

_BLOCKED_HOSTNAMES = frozenset(
    {"localhost", "metadata", "metadata.google.internal", "metadata.goog"}
)

_DEFAULT_PORTS = {"http": 80, "https": 443}

Resolver = Callable[[str], Iterable[str]]
AsyncResolver = Callable[[str], Awaitable[Iterable[str]]]
Clock = Callable[[], float]

#: One label of a numeric IPv4 form: decimal, octal or hex, with shorthand.
_NUMERIC_LABEL_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)$")


def _default_resolver(hostname: str) -> tuple[str, ...]:
    """Resolve all A/AAAA addresses for ``hostname``."""
    infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    addresses: list[str] = []
    for family, _type, _proto, _canonname, sockaddr in infos:
        if family in (socket.AF_INET, socket.AF_INET6):
            addresses.append(str(sockaddr[0]))
    return tuple(addresses)


def _is_numeric_hostname(name: str) -> bool:
    labels = name.split(".")
    if not labels:
        return False
    return all(_NUMERIC_LABEL_RE.fullmatch(label) is not None for label in labels)


class UrlGuardPlugin(Plugin):
    """Pin every request to the configured origin and refuse non-public hosts."""

    id = "url_guard"
    slot = PluginSlot.SECURITY
    protected = True

    def __init__(
        self,
        base_url: str,
        *,
        allow_private_network: bool = False,
        resolver: Resolver | None = None,
        async_resolver: AsyncResolver | None = None,
        cache_ttl: float = 300.0,
        clock: Clock = time.monotonic,
    ) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in _DEFAULT_PORTS or not parts.hostname:
            raise ConfigurationError(
                f"URL guard needs an absolute http(s) base URL, got {base_url!r}"
            )
        if parts.username is not None or parts.password is not None:
            raise ConfigurationError("URL guard base URL must not contain userinfo")
        if (
            isinstance(cache_ttl, bool)
            or not isinstance(cache_ttl, (int, float))
            or not math.isfinite(cache_ttl)
            or cache_ttl < 0
        ):
            raise ConfigurationError("URL guard cache_ttl must be a finite number >= 0")
        port = _port(parts)
        self._scheme = parts.scheme
        self._host = parts.hostname.lower()
        self._port = port
        self._allow_private_network = allow_private_network
        self._resolver: Resolver | None = resolver
        self._async_resolver = async_resolver
        self._cache_ttl = float(cache_ttl)
        self._clock = clock
        self._cache: dict[str, float] = {}
        self._cache_lock = threading.Lock()
        if self._async_resolver is not None:
            # Static prechecks only: never call a sync resolver eagerly when
            # an async resolver is configured. DNS is deferred to request time
            # so the async path uses async_resolver and sync uses its fallback.
            self._precheck_hostname(self._host)
        else:
            # Validate the base host once without seeding the request cache:
            # the first request still resolves through the sync resolver.
            self._check_network(self._host, remember=False)
        self._origin = f"{self._scheme}://{self._host}:{self._port}"

    def before_request(self, ctx: RequestContext) -> None:
        self.validate_url(ctx.url)

    async def before_request_async(self, ctx: RequestContext) -> None:
        await self.validate_url_async(ctx.url)

    def clear_cache(self) -> None:
        """Forget cached resolved hostnames."""
        with self._cache_lock:
            self._cache.clear()

    def validate_url(self, url: str) -> None:
        """Reject ``url`` unless it is on the configured origin and public enough."""
        hostname = self._validate_origin(url)
        self._check_network(hostname)

    async def validate_url_async(self, url: str) -> None:
        """Async variant that never blocks the event loop on DNS."""
        hostname = self._validate_origin(url)
        await self._acheck_network(hostname)

    def _validate_origin(self, url: str) -> str:
        parts = urlsplit(url)
        if parts.scheme not in _DEFAULT_PORTS:
            raise ConfigurationError(f"URL must be absolute http(s): {url!r}")
        if parts.username is not None or parts.password is not None:
            raise ConfigurationError("URL must not contain userinfo")
        if not parts.hostname:
            raise ConfigurationError(f"URL has no host: {url!r}")
        origin = (parts.scheme, parts.hostname.lower(), _port(parts))
        if origin != (self._scheme, self._host, self._port):
            raise ConfigurationError(f"URL {url!r} leaves the configured origin {self._origin}")
        return parts.hostname

    def _precheck_hostname(self, hostname: str) -> str | None:
        """Validate literal/blocked hostnames; return name needing DNS or ``None``."""
        if self._allow_private_network:
            return None
        name = hostname.lower().rstrip(".")
        if not name:
            raise ConfigurationError(f"URL guard blocks empty hostname {hostname!r}")
        if name in _BLOCKED_HOSTNAMES or name.endswith(".localhost"):
            raise ConfigurationError(f"URL guard blocks local hostname {hostname!r}")
        try:
            literal: ipaddress.IPv4Address | ipaddress.IPv6Address | None = ipaddress.ip_address(
                name
            )
        except ValueError:
            literal = None
        if literal is not None:
            if isinstance(literal, ipaddress.IPv4Address) and str(literal) != name:
                raise ConfigurationError(
                    f"URL guard blocks non-canonical numeric host {hostname!r}"
                )
            self._require_public(literal, hostname)
            return None
        if _is_numeric_hostname(name):
            raise ConfigurationError(f"URL guard blocks non-canonical numeric host {hostname!r}")
        return name

    def _check_network(self, hostname: str, *, remember: bool = True) -> None:
        name = self._precheck_hostname(hostname)
        if name is None or self._cached(name):
            return
        answers = self._resolve(name)
        self._validate_answers(name, answers)
        if remember:
            self._remember(name)

    async def _acheck_network(self, hostname: str) -> None:
        name = self._precheck_hostname(hostname)
        if name is None or self._cached(name):
            return
        answers = await self._aresolve(name)
        self._validate_answers(name, answers)
        self._remember(name)

    def _cached(self, name: str) -> bool:
        if self._cache_ttl <= 0:
            return False
        with self._cache_lock:
            expiry = self._cache.get(name)
            if expiry is None:
                return False
            if self._clock() < expiry:
                return True
            del self._cache[name]
            return False

    def _remember(self, name: str) -> None:
        if self._cache_ttl <= 0:
            return
        with self._cache_lock:
            self._cache[name] = self._clock() + self._cache_ttl

    def _resolve(self, hostname: str) -> tuple[str, ...]:
        resolver = self._resolver if self._resolver is not None else _default_resolver
        try:
            return tuple(str(address) for address in resolver(hostname))
        except ConfigurationError:
            raise
        except Exception as exc:
            raise ConfigurationError(
                f"URL guard could not resolve hostname {hostname!r}: {type(exc).__name__}: {exc}"
            ) from exc

    async def _aresolve(self, hostname: str) -> tuple[str, ...]:
        if self._async_resolver is not None:
            try:
                raw = await self._async_resolver(hostname)
                return tuple(str(address) for address in raw)
            except ConfigurationError:
                raise
            except Exception as exc:
                raise ConfigurationError(
                    f"URL guard could not resolve hostname {hostname!r}:"
                    f" {type(exc).__name__}: {exc}"
                ) from exc
        return await asyncio.to_thread(self._resolve, hostname)

    def _validate_answers(self, name: str, answers: tuple[str, ...]) -> None:
        if not answers:
            raise ConfigurationError(f"URL guard could not resolve hostname {name!r}")
        for answer in answers:
            try:
                address = ipaddress.ip_address(str(answer).split("%", 1)[0])
            except ValueError as exc:
                raise ConfigurationError(
                    f"URL guard got invalid address {answer!r} for hostname {name!r}"
                ) from exc
            self._require_public(address, name)

    @staticmethod
    def _require_public(
        address: ipaddress.IPv4Address | ipaddress.IPv6Address, hostname: str
    ) -> None:
        candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [address]
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            candidates.append(address.ipv4_mapped)
        for candidate in candidates:
            if (
                not candidate.is_global
                or candidate.is_multicast
                or candidate.is_link_local
                or candidate.is_reserved
                or candidate.is_loopback
                or candidate.is_private
                or candidate.is_unspecified
            ):
                raise ConfigurationError(
                    f"URL guard blocks {hostname!r} resolving to non-public address {candidate}"
                    " (set allow_private_network=True to opt in)"
                )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(origin={self._origin!r},"
            f" allow_private_network={self._allow_private_network!r})"
        )


def _port(parts: SplitResult) -> int:
    try:
        port = parts.port
    except ValueError as exc:
        raise ConfigurationError(f"invalid port in URL: {parts.netloc!r}") from exc
    if port is not None:
        return port
    return _DEFAULT_PORTS[parts.scheme]
