"""Error hierarchy, RFC 9457 problem parsing and configurable error mapping.

The shared hierarchy provides a configurable :class:`ClientError` base, typed
status/transport/configuration/protocol errors and the canonical RFC 9457
``Problem``/``FieldError`` data. :class:`ErrorMapper` is the single mapping
point from an HTTP error response to a typed client error; applications can
pass a custom base class or hook to keep their own public error names while
still sharing the mapping and parsing logic.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from email.utils import parsedate_to_datetime
from typing import Any, ClassVar

from .redaction import Redactor

__all__ = [
    "RETRYABLE_STATUSES",
    "AuthenticationError",
    "ClientError",
    "ConfigurationError",
    "ConflictError",
    "DEFAULT_ERROR_MAPPER",
    "ErrorFamily",
    "ErrorMapper",
    "ErrorMappingContext",
    "FieldError",
    "NetworkError",
    "NotFoundError",
    "PermissionDeniedError",
    "PluginError",
    "Problem",
    "ProtocolError",
    "RateLimitedError",
    "ResponseTooLargeError",
    "ServerError",
    "StatusError",
    "TimeoutError",
    "TransportError",
    "ValidationFailedError",
    "error_family",
    "error_from_response",
    "parse_field_errors",
    "parse_problem",
    "parse_retry_after",
    "problem_from_payload",
    "redact_error",
]

#: Statuses a retry policy may repeat: rate limiting and transient gateway or
#: upstream failures. Everything else (including every other 4xx) is
#: deterministic.
RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})

_KNOWN_PROBLEM_KEYS = frozenset(
    {
        "type",
        "title",
        "status",
        "detail",
        "instance",
        "code",
        "request_id",
        "errors",
        "blockers",
    }
)


@dataclass(frozen=True, slots=True)
class FieldError:
    """One entry of a problem envelope's ``errors`` array."""

    field: str
    code: str
    detail: str

    @property
    def message(self) -> str:
        """Alias for the canonical ``detail`` string."""
        return self.detail


@dataclass(frozen=True, slots=True)
class Problem:
    """The canonical RFC 9457 problem envelope, parsed once."""

    code: str | None
    detail: str
    status: int | None
    title: str = ""
    type: str = "about:blank"
    instance: str | None = None
    request_id: str | None = None
    errors: tuple[FieldError, ...] = ()
    blockers: tuple[str, ...] = ()
    extensions: Mapping[str, Any] = field(default_factory=dict)

    def fields(self) -> dict[str, list[str]]:
        """Group the errors array by field name, preserving order."""
        grouped: dict[str, list[str]] = {}
        for entry in self.errors:
            details = grouped.setdefault(entry.field, [])
            if entry.detail not in details:
                details.append(entry.detail)
        return grouped


def parse_field_errors(raw: Any) -> tuple[FieldError, ...]:
    """Parse the canonical ``errors`` array leniently.

    Entries without a non-empty string ``field`` and ``detail`` are skipped;
    a missing ``code`` becomes the empty string so older envelopes that only
    carried ``field``/``detail`` (Dispatch) still parse.
    """
    if not isinstance(raw, list):
        return ()
    entries: list[FieldError] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        field_name = entry.get("field")
        detail = entry.get("detail")
        code = entry.get("code")
        if not isinstance(field_name, str) or not field_name:
            continue
        if not isinstance(detail, str) or not detail:
            continue
        code_text = code if isinstance(code, str) else ""
        entries.append(FieldError(field=field_name, code=code_text, detail=detail))
    return tuple(entries)


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _blockers(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    return tuple(entry for entry in raw if isinstance(entry, str) and entry)


def problem_from_payload(
    payload: Any,
    *,
    status: int | None = None,
    request_id: str | None = None,
) -> Problem | None:
    """Parse one decoded problem payload (a mapping) leniently."""
    if not isinstance(payload, Mapping):
        return None
    if not _KNOWN_PROBLEM_KEYS & set(payload):
        return None
    raw_status = payload.get("status")
    parsed_status = (
        raw_status if isinstance(raw_status, int) and not isinstance(raw_status, bool) else status
    )
    title = _optional_str(payload.get("title")) or ""
    detail = _optional_str(payload.get("detail")) or title
    if not detail:
        detail = f"HTTP {parsed_status}" if parsed_status is not None else ""
    extensions = {key: value for key, value in payload.items() if key not in _KNOWN_PROBLEM_KEYS}
    return Problem(
        code=_optional_str(payload.get("code")),
        detail=detail,
        status=parsed_status,
        title=title,
        type=_optional_str(payload.get("type")) or "about:blank",
        instance=_optional_str(payload.get("instance")),
        request_id=_optional_str(payload.get("request_id")) or request_id,
        errors=parse_field_errors(payload.get("errors")),
        blockers=_blockers(payload.get("blockers")),
        extensions=extensions,
    )


def parse_problem(
    content: bytes,
    *,
    status: int | None = None,
    request_id: str | None = None,
) -> Problem | None:
    """Parse an RFC 9457 JSON body; ``None`` for empty or non-object bodies."""
    if not content:
        return None
    try:
        payload = json.loads(content)
    except UnicodeDecodeError, ValueError:
        return None
    return problem_from_payload(payload, status=status, request_id=request_id)


def parse_retry_after(value: str | None, *, now: float | None = None) -> float | None:
    """Parse a ``Retry-After`` header (delta-seconds or HTTP-date).

    Negative or non-finite delta-seconds are rejected (``None``). An HTTP-date
    in the past yields ``0.0``; an unparseable or naive date yields ``None``.
    """
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        try:
            when = parsedate_to_datetime(text)
        except TypeError, ValueError:
            return None
        if when is None or when.tzinfo is None:
            return None
        current = time.time() if now is None else now
        seconds = max(0.0, when.timestamp() - current)
    else:
        if not math.isfinite(seconds) or seconds < 0:
            return None
    return seconds


def _header(headers: Mapping[str, str], name: str) -> str | None:
    wanted = name.lower()
    for key, value in headers.items():
        if key.lower() == wanted:
            return value
    return None


def problem_retry_after(headers: Mapping[str, str], *, now: float | None = None) -> float | None:
    """Parse the ``Retry-After`` header from ``headers``."""
    return parse_retry_after(_header(headers, "retry-after"), now=now)


class ClientError(Exception):
    """Base class for every error raised by clients built on quoin-client.

    Attributes mirror an RFC 9457 problem envelope plus HTTP context: ``code``,
    ``message`` (also available as ``detail``), ``status``, ``title``,
    ``type``, ``instance``, ``request_id``, ``errors`` (typed field errors),
    ``fields`` (grouped by field name), ``retryable``, optional ``retry_after``
    and the parsed ``problem`` when available.
    """

    default_code: ClassVar[str] = "client_error"
    default_retryable: ClassVar[bool] = False

    code: str
    message: str
    status: int | None
    title: str | None
    type: str | None
    instance: str | None
    request_id: str | None
    errors: tuple[FieldError, ...]
    blockers: tuple[str, ...]
    retryable: bool
    retry_after: float | None
    problem: Problem | None

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status: int | None = None,
        title: str | None = None,
        type: str | None = None,
        instance: str | None = None,
        request_id: str | None = None,
        errors: tuple[FieldError, ...] | None = None,
        blockers: tuple[str, ...] = (),
        retryable: bool | None = None,
        retry_after: float | None = None,
        problem: Problem | None = None,
        fields: Mapping[str, list[str]] | None = None,
    ) -> None:
        if problem is not None:
            message = problem.detail or problem.title or message
            code = code if code is not None else problem.code
            status = problem.status if status is None else status
            title = title if title is not None else (problem.title or None)
            type = type if type is not None else problem.type
            instance = instance if instance is not None else problem.instance
            request_id = request_id if request_id is not None else problem.request_id
            if errors is None:
                errors = problem.errors
            if not blockers:
                blockers = problem.blockers
        entries = tuple(errors or ())
        if not entries and fields:
            legacy: list[FieldError] = []
            for name, details in fields.items():
                seen: set[str] = set()
                for detail in details:
                    if detail not in seen:
                        seen.add(detail)
                        legacy.append(FieldError(field=name, code="", detail=detail))
            entries = tuple(legacy)
        super().__init__(message)
        self.message = message
        self.code = self.default_code if code is None else code
        self.status = status
        self.title = title
        self.type = type
        self.instance = instance
        self.request_id = request_id
        self.errors = entries
        self.blockers = tuple(blockers)
        self.retryable = self.default_retryable if retryable is None else retryable
        self.retry_after = retry_after
        self.problem = problem

    @property
    def detail(self) -> str:
        """Alias for the canonical ``message``/``detail`` string."""
        return self.message

    @detail.setter
    def detail(self, value: str) -> None:
        self.message = value
        self.args = (value,)

    @property
    def fields(self) -> dict[str, list[str]]:
        """Field-level errors grouped by field name."""
        grouped: dict[str, list[str]] = {}
        for entry in self.errors:
            details = grouped.setdefault(entry.field, [])
            if entry.detail not in details:
                details.append(entry.detail)
        return grouped

    def __str__(self) -> str:
        context = [self.code]
        if self.status is not None:
            context.append(f"HTTP {self.status}")
        if self.request_id:
            context.append(f"request_id={self.request_id}")
        return f"{self.message} ({'; '.join(context)})"

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self.message!r}, code={self.code!r},"
            f" status={self.status!r}, request_id={self.request_id!r})"
        )


class ConfigurationError(ClientError):
    """Invalid base URL, timeout, retry policy, query/body or plugin config."""

    default_code = "configuration_error"


class TransportError(ClientError):
    """The request never produced a usable HTTP response."""

    default_code = "transport_error"
    default_retryable = True


class NetworkError(TransportError):
    """A connect, TLS, DNS or read/write failure before a complete response."""

    default_code = "transport_error"


class TimeoutError(TransportError):  # noqa: A001 - intentional public error name
    """The request exceeded its connect/read/write/pool timeout."""

    default_code = "timeout"


class StatusError(ClientError):
    """Base class for errors mapped from an HTTP response status."""

    default_code = "http_error"


class AuthenticationError(StatusError):
    """HTTP 401: the credential is missing, invalid, expired or revoked."""

    default_code = "authentication_failed"


class PermissionDeniedError(StatusError):
    """HTTP 403: the credential is valid but lacks permission or scope."""

    default_code = "permission_denied"


class NotFoundError(StatusError):
    """HTTP 404: the addressed object does not exist or is not visible."""

    default_code = "not_found"


class ConflictError(StatusError):
    """HTTP 409: the request conflicts with the current state."""

    default_code = "conflict"


class ValidationFailedError(StatusError):
    """HTTP 400/422: the request body or parameters were rejected."""

    default_code = "validation_failed"


class RateLimitedError(StatusError):
    """HTTP 429: back off; ``retry_after`` carries the server hint in seconds."""

    default_code = "rate_limited"
    default_retryable = True

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        retryable: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(message, retryable=retryable, retry_after=retry_after, **kwargs)


class ServerError(StatusError):
    """HTTP 5xx: the server failed; transient statuses are retryable."""

    default_code = "server_error"


class ProtocolError(ClientError):
    """The response body was not the JSON envelope the API promises."""

    default_code = "protocol_error"


class ResponseTooLargeError(ProtocolError):
    """The response body exceeded the transport's bounded read limit."""

    default_code = "response_too_large"


class PluginError(ClientError):
    """A plugin aborted the call or failed outside best-effort mode."""

    default_code = "plugin_error"

    plugin_id: str | None

    def __init__(self, message: str, *, plugin_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.plugin_id = plugin_id


@dataclass(frozen=True)
class ErrorFamily:
    """The concrete error classes used for one configurable client base."""

    base: type[ClientError]
    configuration: type[ClientError]
    transport: type[ClientError]
    network: type[ClientError]
    timeout: type[ClientError]
    authentication: type[ClientError]
    permission_denied: type[ClientError]
    not_found: type[ClientError]
    conflict: type[ClientError]
    validation_failed: type[ClientError]
    rate_limited: type[ClientError]
    server: type[ClientError]
    protocol: type[ClientError]
    response_too_large: type[ClientError]
    plugin: type[ClientError]

    def status_class(self, status: int) -> type[ClientError]:
        """The built-in class for an HTTP status (``base`` when unmapped)."""
        if status == 401:
            return self.authentication
        if status == 403:
            return self.permission_denied
        if status == 404:
            return self.not_found
        if status == 409:
            return self.conflict
        if status in (400, 422):
            return self.validation_failed
        if status == 429:
            return self.rate_limited
        if 500 <= status <= 599:
            return self.server
        return self.base


def _canonical_family() -> ErrorFamily:
    return ErrorFamily(
        base=ClientError,
        configuration=ConfigurationError,
        transport=TransportError,
        network=NetworkError,
        timeout=TimeoutError,
        authentication=AuthenticationError,
        permission_denied=PermissionDeniedError,
        not_found=NotFoundError,
        conflict=ConflictError,
        validation_failed=ValidationFailedError,
        rate_limited=RateLimitedError,
        server=ServerError,
        protocol=ProtocolError,
        response_too_large=ResponseTooLargeError,
        plugin=PluginError,
    )


_FAMILY_CACHE: dict[int, ErrorFamily] = {}


def error_family(base: type[ClientError] = ClientError) -> ErrorFamily:
    """Return an error family whose classes inherit from ``base``.

    For ``base is ClientError`` the canonical module classes are returned.
    Any other base produces thin subclasses (cached per base) that satisfy both
    ``isinstance(error, base)`` and ``isinstance(error, <canonical class>)``.
    """
    if not isinstance(base, type) or not issubclass(base, ClientError):
        raise TypeError("base must be a ClientError subclass")
    canonical = _canonical_family()
    if base is ClientError:
        return canonical
    cache_key = id(base)
    cached = _FAMILY_CACHE.get(cache_key)
    if cached is not None and cached.base is base:
        return cached

    def derived(parent: type[ClientError]) -> type[ClientError]:
        name = parent.__name__
        namespace = {
            "__module__": base.__module__,
            "__doc__": parent.__doc__,
            "default_code": parent.default_code,
            "default_retryable": parent.default_retryable,
        }
        try:
            return type(name, (base, parent), namespace)
        except TypeError:
            return type(name, (base,), namespace)

    family = ErrorFamily(
        base=base,
        configuration=derived(canonical.configuration),
        transport=derived(canonical.transport),
        network=derived(canonical.network),
        timeout=derived(canonical.timeout),
        authentication=derived(canonical.authentication),
        permission_denied=derived(canonical.permission_denied),
        not_found=derived(canonical.not_found),
        conflict=derived(canonical.conflict),
        validation_failed=derived(canonical.validation_failed),
        rate_limited=derived(canonical.rate_limited),
        server=derived(canonical.server),
        protocol=derived(canonical.protocol),
        response_too_large=derived(canonical.response_too_large),
        plugin=derived(canonical.plugin),
    )
    _FAMILY_CACHE[cache_key] = family
    return family


@dataclass(frozen=True)
class ErrorMappingContext:
    """Everything a custom error mapping hook can inspect."""

    status: int
    headers: Mapping[str, str]
    request_id: str | None
    problem: Problem | None
    content: bytes


ErrorHook = Callable[[ErrorMappingContext], ClientError | None]


class ErrorMapper:
    """Map HTTP error responses and transport failures onto typed errors.

    ``base``/``family`` select the public error classes, ``status_overrides``
    and ``code_overrides`` specialize particular responses, and ``hook``
    receives the parsed context before built-in mapping for fully custom
    decisions. Returning ``None`` from the hook falls through.
    """

    def __init__(
        self,
        *,
        base: type[ClientError] | None = None,
        family: ErrorFamily | None = None,
        strict_problem: bool = False,
        status_overrides: Mapping[int, type[ClientError]] | None = None,
        code_overrides: Mapping[tuple[int, str], type[ClientError]] | None = None,
        hook: ErrorHook | None = None,
        now: Callable[[], float] = time.time,
    ) -> None:
        if family is not None and base is not None:
            raise ConfigurationError("pass either base or family, not both")
        self.family = (
            family if family is not None else error_family(ClientError if base is None else base)
        )
        self.strict_problem = strict_problem
        self.status_overrides = dict(status_overrides or {})
        self.code_overrides = dict(code_overrides or {})
        self.hook = hook
        self._now = now

    def configuration(self, message: str) -> ClientError:
        """Build a configuration error in this mapper's family."""
        return self.family.configuration(message)

    def protocol(
        self,
        message: str,
        *,
        status: int | None = None,
        request_id: str | None = None,
        retryable: bool = False,
    ) -> ClientError:
        """Build a protocol error in this mapper's family."""
        return self.family.protocol(
            message, status=status, request_id=request_id, retryable=retryable
        )

    def transport(
        self,
        message: str,
        *,
        timeout: bool = False,
        request_id: str | None = None,
        retryable: bool = True,
    ) -> ClientError:
        """Build a timeout or network error in this mapper's family."""
        cls = self.family.timeout if timeout else self.family.network
        return cls(message, request_id=request_id, retryable=retryable)

    def from_response(
        self,
        *,
        status: int,
        content: bytes = b"",
        headers: Mapping[str, str] | None = None,
        request_id: str | None = None,
    ) -> ClientError:
        """Map one HTTP error response onto this mapper's error family."""
        response_headers = headers or {}
        resolved_request_id = request_id or _header(response_headers, "x-request-id")
        problem = parse_problem(content, status=status, request_id=resolved_request_id)
        context = ErrorMappingContext(
            status=status,
            headers=response_headers,
            request_id=resolved_request_id,
            problem=problem,
            content=content,
        )
        if self.hook is not None:
            custom = self.hook(context)
            if custom is not None:
                return custom
        retryable = status in RETRYABLE_STATUSES
        if problem is None and self.strict_problem:
            return self.family.protocol(
                f"API returned a non-JSON or malformed error response (HTTP {status}).",
                status=status,
                request_id=resolved_request_id,
                retryable=retryable,
            )
        code = (problem.code if problem is not None else None) or f"http_{status}"
        message = (
            (problem.detail if problem is not None else "")
            or (problem.title if problem is not None else "")
            or f"HTTP {status}"
        )
        error_cls = self._select_class(status, code)
        retry_after = problem_retry_after(response_headers, now=self._now())
        common: dict[str, Any] = {
            "code": code,
            "status": status,
            "title": (problem.title or None) if problem is not None else None,
            "type": problem.type if problem is not None else None,
            "instance": problem.instance if problem is not None else None,
            "request_id": (
                (problem.request_id if problem is not None else None) or resolved_request_id
            ),
            "errors": problem.errors if problem is not None else (),
            "blockers": problem.blockers if problem is not None else (),
            "retryable": retryable,
            "retry_after": retry_after,
            "problem": problem,
        }
        if issubclass(error_cls, RateLimitedError):
            return error_cls(message, **common)
        return error_cls(message, **common)

    def _select_class(self, status: int, code: str) -> type[ClientError]:
        override = self.code_overrides.get((status, code))
        if override is not None:
            return override
        override = self.status_overrides.get(status)
        if override is not None:
            return override
        return self.family.status_class(status)


DEFAULT_ERROR_MAPPER = ErrorMapper()


def error_from_response(
    *,
    status: int,
    content: bytes = b"",
    headers: Mapping[str, str] | None = None,
    request_id: str | None = None,
    mapper: ErrorMapper | None = None,
    error_cls: type[ClientError] | None = None,
    hook: ErrorHook | None = None,
    strict_problem: bool | None = None,
    now: Callable[[], float] = time.time,
) -> ClientError:
    """Map one HTTP error response onto the typed hierarchy.

    Convenience wrapper over :class:`ErrorMapper`. Pass ``mapper`` for a
    preconfigured mapper, or ``error_cls``/``hook``/``strict_problem`` to build
    one for this call.
    """
    selected = mapper
    if selected is None:
        if error_cls is not None or hook is not None or strict_problem is not None:
            selected = ErrorMapper(
                base=error_cls or ClientError,
                strict_problem=bool(strict_problem),
                hook=hook,
                now=now,
            )
        else:
            selected = DEFAULT_ERROR_MAPPER
    return selected.from_response(
        status=status,
        content=content,
        headers=headers,
        request_id=request_id,
    )


def _redact_field_error(entry: FieldError, redactor: Redactor) -> FieldError:
    return replace(
        entry,
        field=redactor.redact(entry.field),
        code=redactor.redact(entry.code),
        detail=redactor.redact(entry.detail),
    )


def _redact_problem(problem: Problem, redactor: Redactor) -> Problem:
    return replace(
        problem,
        code=redactor.redact(problem.code) if problem.code is not None else None,
        detail=redactor.redact(problem.detail),
        title=redactor.redact(problem.title),
        type=redactor.redact(problem.type),
        instance=redactor.redact(problem.instance) if problem.instance is not None else None,
        request_id=(
            redactor.redact(problem.request_id) if problem.request_id is not None else None
        ),
        errors=tuple(_redact_field_error(entry, redactor) for entry in problem.errors),
        blockers=tuple(redactor.redact(item) for item in problem.blockers),
        extensions=redactor.redact_data(problem.extensions),
    )


def redact_error(error: ClientError, redactor: Redactor) -> ClientError:
    """Scrub secrets from every text field of ``error`` in place."""
    redacted_message = redactor.redact(error.message)
    if redacted_message != error.message:
        error.message = redacted_message
        error.args = (redacted_message,)
    error.code = redactor.redact(error.code)
    if error.title is not None:
        error.title = redactor.redact(error.title)
    if error.type is not None:
        error.type = redactor.redact(error.type)
    if error.instance is not None:
        error.instance = redactor.redact(error.instance)
    if error.request_id is not None:
        error.request_id = redactor.redact(error.request_id)
    error.errors = tuple(_redact_field_error(entry, redactor) for entry in error.errors)
    error.blockers = tuple(redactor.redact(item) for item in error.blockers)
    plugin_id = getattr(error, "plugin_id", None)
    if isinstance(plugin_id, str):
        error.plugin_id = redactor.redact(plugin_id)  # type: ignore[attr-defined]
    if error.problem is not None:
        error.problem = _redact_problem(error.problem, redactor)
    notes = getattr(error, "__notes__", None)
    if isinstance(notes, list):
        notes[:] = [redactor.redact(note) for note in notes]
    return error
