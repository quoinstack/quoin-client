"""Operation execution: preparation, plugin pipeline, retries and result mapping.

The executor is the single owner of retries and the only place that turns a raw
response into a typed result or a :class:`~quoin_client.errors.ClientError`. It
never branches on an operation id: method, path, models, retry safety, timeout
and response kind all come from the registry metadata.

Two thin executors share :class:`_ExecutorCore`: :class:`SyncExecutor` sends
through a ``SyncTransport`` and :class:`AsyncExecutor` awaits an
``AsyncTransport``. Everything else - path/query/body rendering, plugin
contexts, retry decisions, error mapping, redaction and the optional circuit
breaker - is identical and covered by the sync/async parity test.
"""

from __future__ import annotations

import asyncio
import builtins
import json
import random
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cache
from typing import Any, NoReturn
from urllib.parse import quote

import httpx
from pydantic import BaseModel, SecretStr, TypeAdapter, ValidationError

from .errors import (
    DEFAULT_ERROR_MAPPER,
    ClientError,
    ConfigurationError,
    ErrorMapper,
    TransportError,
    redact_error,
)
from .plugins.base import (
    BodyValue,
    ErrorContext,
    PluginChain,
    PluginIssue,
    QueryValue,
    RequestContext,
    ResponseContext,
)
from .redaction import Redactor
from .registry import (
    Operation,
    OperationRegistry,
    ReplaySemantics,
    ResponseKind,
    path_placeholders,
)
from .retry import RetryDecision, RetryPolicy
from .transport import (
    DEFAULT_TIMEOUT,
    AsyncTransport,
    PreparedRequest,
    RawResponse,
    SyncTransport,
    Timeout,
)

__all__ = [
    "AsyncExecutor",
    "CircuitBreaker",
    "CircuitState",
    "OperationResult",
    "PluginIssue",
    "SyncExecutor",
]

Clock = Callable[[], float]
Sleep = Callable[[float], None]
AsyncSleep = Callable[[float], Awaitable[None]]
Rand = Callable[[], float]

#: The data shape returned by a successful call.
ResultData = BaseModel | Mapping[str, Any] | list[Any] | tuple[Any, ...] | None


@dataclass(frozen=True, slots=True)
class OperationResult:
    """The typed outcome of one successful logical call."""

    operation_id: str
    status: int
    data: ResultData
    headers: Mapping[str, str]
    request_id: str | None
    attempts: int
    replayed: bool = False
    plugin_issues: tuple[PluginIssue, ...] = ()


class CircuitState(StrEnum):
    """Circuit breaker states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """In-process circuit breaker: short-circuit a dead peer, never retry.

    It opens after ``failure_threshold`` consecutive transport/5xx failures,
    stays open for ``recovery_timeout`` seconds (15 minutes by default) and
    then allows exactly one half-open probe. Any answered response - 4xx
    included - counts as success for the breaker: the peer is alive.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout: float = 900.0,
        clock: Clock = time.monotonic,
    ) -> None:
        if (
            isinstance(failure_threshold, bool)
            or not isinstance(failure_threshold, int)
            or failure_threshold < 1
        ):
            raise ConfigurationError("circuit failure_threshold must be an integer >= 1")
        if (
            isinstance(recovery_timeout, bool)
            or not isinstance(recovery_timeout, (int, float))
            or recovery_timeout < 0
        ):
            raise ConfigurationError("circuit recovery_timeout must be >= 0")
        self._failure_threshold = failure_threshold
        self._recovery_timeout = float(recovery_timeout)
        self._clock = clock
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False

    @property
    def state(self) -> CircuitState:
        if self._opened_at is None:
            return CircuitState.CLOSED
        if self._clock() - self._opened_at >= self._recovery_timeout:
            return CircuitState.HALF_OPEN
        return CircuitState.OPEN

    def acquire(self) -> bool:
        """Allow one attempt or raise ``TransportError`` when open.

        Returns ``True`` when this call owns the half-open probe slot.
        """
        state = self.state
        if state is CircuitState.OPEN:
            raise TransportError(
                "circuit breaker is open after repeated transport/5xx failures",
                retryable=False,
            )
        if state is CircuitState.HALF_OPEN:
            if self._probe_in_flight:
                raise TransportError(
                    "circuit breaker is half-open; a probe is already in flight",
                    retryable=False,
                )
            self._probe_in_flight = True
            return True
        return False

    def release_probe(self) -> None:
        """Release a half-open probe that ended without a recorded outcome."""
        self._probe_in_flight = False

    def record_success(self) -> None:
        """Close the circuit (also used for any answered 4xx)."""
        self._consecutive_failures = 0
        self._opened_at = None
        self._probe_in_flight = False

    def record_failure(self) -> None:
        """Count one transport/5xx failure and open the circuit when over the limit."""
        self._consecutive_failures += 1
        if self._opened_at is not None or self._consecutive_failures >= self._failure_threshold:
            self._opened_at = self._clock()
        self._probe_in_flight = False

    def record_status(self, status: int) -> None:
        """Record a final HTTP status: 5xx fails, everything else is a live peer."""
        if status >= 500:
            self.record_failure()
        else:
            self.record_success()


@cache
def _adapter(model: Any) -> TypeAdapter[Any]:
    return TypeAdapter(model)


def _model_name(model: Any) -> str:
    return model.__name__ if isinstance(model, type) else str(model)


def _header(headers: Mapping[str, str], name: str) -> str | None:
    wanted = name.lower()
    for key, value in headers.items():
        if key.lower() == wanted:
            return value
    return None


class _ExecutorCore:
    """Transport-independent half of both executors."""

    def __init__(
        self,
        *,
        registry: OperationRegistry,
        base_url: str,
        chain: PluginChain | None = None,
        retry: RetryPolicy | None = None,
        timeout: Timeout | None = None,
        breaker: CircuitBreaker | None = None,
        clock: Clock = time.monotonic,
        error_mapper: ErrorMapper | None = None,
        redact_secrets: Iterable[str | SecretStr] = (),
        validate_query: bool = False,
        validate_body: bool = True,
        retry_overrides: Mapping[str, RetryPolicy] | None = None,
        rand: Rand = random.random,
    ) -> None:
        self._registry = registry
        self._base_url = base_url
        self._chain = chain if chain is not None else PluginChain(())
        redactor = Redactor(redact_secrets)
        for plugin in self._chain.plugins:
            plugin_redactor = getattr(plugin, "redactor", None)
            if isinstance(plugin_redactor, Redactor):
                redactor = redactor.merged_with(plugin_redactor)
        self._redactor = redactor
        self._retry = retry if retry is not None else RetryPolicy()
        self._retry_overrides = dict(retry_overrides or {})
        self._timeout = timeout if timeout is not None else DEFAULT_TIMEOUT
        self._clock = clock
        self._breaker = breaker
        self._mapper = error_mapper if error_mapper is not None else DEFAULT_ERROR_MAPPER
        self._validate_query = validate_query
        self._validate_body = validate_body
        self._rand = rand

    def _resolve(self, operation_id: str) -> Operation:
        try:
            return self._registry.get(operation_id)
        except KeyError:
            raise self._mapper.configuration(f"unknown operation id: {operation_id!r}") from None

    def _context(
        self,
        operation: Operation,
        *,
        path_params: Mapping[str, object] | None,
        query: Mapping[str, QueryValue] | None,
        body: BodyValue,
        headers: Mapping[str, str] | None,
        idempotency_key: str | None,
        request_id: str | None,
    ) -> RequestContext:
        path = self._render_path(operation, path_params)
        normalized_body = self._normalize_body(operation, body)
        request_headers: dict[str, str] = {"Accept": "application/json"}
        if normalized_body is not None:
            request_headers["Content-Type"] = "application/json"
        if headers:
            request_headers.update(headers)
        return RequestContext(
            operation=operation,
            base_url=self._base_url,
            path=path,
            headers=request_headers,
            query=self._normalize_query(operation, query),
            body=normalized_body,
            idempotency_key=idempotency_key,
            request_id=request_id,
        )

    def _render_path(self, operation: Operation, path_params: Mapping[str, object] | None) -> str:
        params = dict(path_params or {})
        placeholders = path_placeholders(operation.path)
        unknown = sorted(set(params) - set(placeholders))
        if unknown:
            raise self._mapper.configuration(
                f"{operation.id}: unexpected path parameter(s): {', '.join(unknown)}"
            )
        missing = [name for name in placeholders if name not in params]
        if missing:
            raise self._mapper.configuration(
                f"{operation.id}: missing path parameter(s): {', '.join(missing)}"
            )
        path = operation.path
        for name in placeholders:
            path = path.replace("{" + name + "}", quote(str(params[name]), safe=""))
        return path

    def _normalize_query(
        self, operation: Operation, query: Mapping[str, QueryValue] | None
    ) -> Mapping[str, QueryValue] | None:
        if query is None:
            return None
        if not self._validate_query:
            return query
        normalized = {name: value for name, value in query.items() if value is not None}
        allowed = set(operation.query_params)
        unknown = sorted(set(normalized) - allowed)
        if unknown:
            allowed_text = ", ".join(sorted(allowed)) or "none"
            raise self._mapper.configuration(
                f"{operation.id}: unknown query parameter(s) {', '.join(unknown)};"
                f" allowed: {allowed_text}"
            )
        return normalized

    def _normalize_body(self, operation: Operation, body: BodyValue) -> BodyValue:
        if not self._validate_body:
            return body
        model = operation.request_model
        if model is None:
            if body is not None:
                raise self._mapper.configuration(f"{operation.id} takes no request body")
            return None
        if body is None:
            if operation.request_optional:
                return None
            raise self._mapper.configuration(
                f"{operation.id} requires a {model.__name__} request body"
            )
        if isinstance(body, model):
            return body
        if isinstance(body, Mapping):
            try:
                return model.model_validate(body)
            except ValidationError as exc:
                raise self._mapper.configuration(
                    f"{operation.id} body does not match {model.__name__}"
                    f" ({exc.error_count()} error(s))"
                ) from exc
        raise self._mapper.configuration(
            f"{operation.id} body must be {model.__name__} or a mapping, got {type(body).__name__}"
        )

    def _content(self, body: BodyValue) -> bytes | None:
        if body is None:
            return None
        if isinstance(body, BaseModel):
            payload: Any = body.model_dump(mode="json", by_alias=True, exclude_unset=True)
        elif isinstance(body, Mapping):
            payload = dict(body)
        elif isinstance(body, (bytes, bytearray)):
            return bytes(body)
        else:
            raise self._mapper.configuration(
                f"request body must be a BaseModel, a mapping or bytes, got {type(body).__name__}"
            )
        try:
            return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise self._mapper.configuration(
                f"request body is not JSON serializable: {exc}"
            ) from exc

    def _prepare(self, ctx: RequestContext, operation: Operation) -> PreparedRequest:
        timeout = self._timeout
        if operation.timeout_seconds is not None:
            timeout = replace(timeout, read=operation.timeout_seconds)
        content = self._content(ctx.body.get())
        headers = ctx.headers.as_dict()
        if content is not None and not any(name.lower() == "content-type" for name in headers):
            headers["Content-Type"] = "application/json"
        return PreparedRequest(
            method=operation.method,
            url=ctx.url,
            headers=headers,
            content=content,
            timeout=timeout,
        )

    def _setup_request(self, ctx: RequestContext, operation: Operation) -> PreparedRequest:
        try:
            self._chain.before_request(ctx)
            return self._prepare(ctx, operation)
        except ClientError as setup_error:
            self._fail(ctx, setup_error, attempts=0, duration_ms=0.0)
        except Exception as exc:
            self._fail(
                ctx,
                self._mapper.family.plugin(f"request setup failed: {type(exc).__name__}: {exc}"),
                attempts=0,
                duration_ms=0.0,
            )

    async def _setup_request_async(
        self, ctx: RequestContext, operation: Operation
    ) -> PreparedRequest:
        try:
            await self._chain.before_request_async(ctx)
            return self._prepare(ctx, operation)
        except ClientError as setup_error:
            self._fail(ctx, setup_error, attempts=0, duration_ms=0.0)
        except Exception as exc:
            self._fail(
                ctx,
                self._mapper.family.plugin(f"request setup failed: {type(exc).__name__}: {exc}"),
                attempts=0,
                duration_ms=0.0,
            )

    def _map_success(self, operation: Operation, response: RawResponse) -> tuple[ResultData, bool]:
        replayed = (
            operation.replay is ReplaySemantics.HEADER
            and (_header(response.headers, "idempotency-replayed") or "").lower() == "true"
        )
        no_body_status = response.status_code in (204, 205)
        if no_body_status:
            if response.content:
                raise self._mapper.protocol(
                    f"{operation.id} returned {response.status_code} with a body.",
                    status=response.status_code,
                    request_id=response.request_id,
                )
            if (
                operation.response_kind is not ResponseKind.NO_CONTENT
                and operation.response_model is not None
            ):
                raise self._mapper.protocol(
                    f"{operation.id} returned {response.status_code} with no body;"
                    f" expected {_model_name(operation.response_model)}.",
                    status=response.status_code,
                    request_id=response.request_id,
                )
            return None, replayed
        if operation.response_kind is ResponseKind.NO_CONTENT:
            if response.content:
                raise self._mapper.protocol(
                    f"{operation.id} returned {response.status_code} with a body.",
                    status=response.status_code,
                    request_id=response.request_id,
                )
            return None, replayed
        if not response.content:
            if operation.response_model is None and operation.response_kind is ResponseKind.MODEL:
                return None, replayed
            expected = _model_name(operation.response_model) if operation.response_model else "JSON"
            raise self._mapper.protocol(
                f"{operation.id} returned an empty body; expected {expected}.",
                status=response.status_code,
                request_id=response.request_id,
            )
        try:
            payload = json.loads(response.content)
        except (UnicodeDecodeError, ValueError) as exc:
            raise self._mapper.protocol(
                f"{operation.id} returned a body that is not valid JSON.",
                status=response.status_code,
                request_id=response.request_id,
            ) from exc
        model = operation.response_model
        kind = operation.response_kind
        if kind is ResponseKind.ARRAY:
            if not isinstance(payload, list):
                raise self._mapper.protocol(
                    f"{operation.id} expected a JSON array.",
                    status=response.status_code,
                    request_id=response.request_id,
                )
            if model is None:
                return list(payload), replayed
            try:
                return tuple(_adapter(model).validate_python(item) for item in payload), replayed
            except ValidationError as exc:
                raise self._mapper.protocol(
                    f"{operation.id} array items did not match {_model_name(model)}"
                    f" ({exc.error_count()} error(s)).",
                    status=response.status_code,
                    request_id=response.request_id,
                ) from exc
        if kind is ResponseKind.PAGE:
            if not isinstance(payload, Mapping):
                raise self._mapper.protocol(
                    f"{operation.id} expected a JSON object page.",
                    status=response.status_code,
                    request_id=response.request_id,
                )
            if model is None:
                return dict(payload), replayed
            try:
                return _adapter(model).validate_python(payload), replayed
            except ValidationError as exc:
                raise self._mapper.protocol(
                    f"{operation.id} response did not match {_model_name(model)}"
                    f" ({exc.error_count()} error(s)).",
                    status=response.status_code,
                    request_id=response.request_id,
                ) from exc
        if model is None:
            if not isinstance(payload, (Mapping, list)):
                raise self._mapper.protocol(
                    f"{operation.id} returned a scalar body but declares no model.",
                    status=response.status_code,
                    request_id=response.request_id,
                )
            return payload, replayed
        try:
            return _adapter(model).validate_python(payload), replayed
        except ValidationError as exc:
            raise self._mapper.protocol(
                f"{operation.id} response did not match {_model_name(model)}"
                f" ({exc.error_count()} error(s)).",
                status=response.status_code,
                request_id=response.request_id,
            ) from exc

    def _retry_policy_for(self, operation: Operation) -> RetryPolicy:
        return self._retry_overrides.get(operation.id, self._retry)

    def _retry_decision(
        self,
        operation: Operation,
        *,
        attempts: int,
        elapsed: float,
        status: int | None = None,
        transport_error: bool = False,
        retry_after: float | None = None,
    ) -> RetryDecision:
        return self._retry_policy_for(operation).decide(
            method=operation.method,
            retry_safe=operation.retry_safe,
            attempts=attempts,
            elapsed=elapsed,
            status=status,
            transport_error=transport_error,
            retry_after=retry_after,
            rand=self._rand,
        )

    def _transport_error(
        self,
        exc: Exception,
        operation: Operation,
        prepared: PreparedRequest,
    ) -> ClientError:
        if isinstance(exc, ClientError):
            return exc
        request_id = _header(prepared.headers, "x-request-id")
        message = (
            f"{operation.method} {operation.path} failed before a response:"
            f" {type(exc).__name__}: {exc}"
        )
        if isinstance(exc, builtins.TimeoutError) or isinstance(exc, httpx.TimeoutException):
            return self._mapper.transport(
                message, timeout=True, request_id=request_id, retryable=True
            )
        return self._mapper.transport(message, timeout=False, request_id=request_id, retryable=True)

    def _fail(
        self,
        ctx: RequestContext,
        error: ClientError,
        *,
        attempts: int,
        duration_ms: float,
    ) -> NoReturn:
        error_ctx = ErrorContext(
            operation=ctx.operation,
            error=error,
            request_id=error.request_id,
            attempts=attempts,
            duration_ms=duration_ms,
            issues=list(self._redacted_issues(ctx.plugin_issues)),
        )
        self._chain.on_error(error_ctx)
        if error_ctx.redacted_message is not None:
            error.detail = error_ctx.redacted_message
        for name, value in error_ctx.details.items():
            if name == "error_message":
                continue
            error.add_note(f"{name}: {self._redactor.redact(value)}")
        for issue in error_ctx.plugin_issues:
            error.add_note(f"plugin {issue.plugin_id}: {self._redactor.redact(issue.message)}")
        # Final pass after every on_error hook so a redaction plugin also
        # covers details/notes added by other plugins regardless of slot order.
        redact_error(error, self._redactor)
        raise error

    def _mapped_error_response(self, response: RawResponse) -> ClientError:
        return self._mapper.from_response(
            status=response.status_code,
            content=response.content,
            headers=response.headers,
            request_id=response.request_id,
        )

    def _transport_decision(
        self,
        operation: Operation,
        error: ClientError,
        *,
        attempts: int,
        elapsed: float,
    ) -> RetryDecision:
        if not isinstance(error, TransportError):
            return RetryDecision(False, reason=f"{type(error).__name__} is not retryable")
        if not error.retryable:
            return RetryDecision(False, reason="transport error is not retryable")
        return self._retry_decision(
            operation, attempts=attempts, elapsed=elapsed, transport_error=True
        )

    def _redact_issue(self, issue: PluginIssue) -> PluginIssue:
        message = self._redactor.redact(issue.message)
        if message == issue.message:
            return issue
        return PluginIssue(plugin_id=issue.plugin_id, message=message)

    def _redacted_issues(self, issues: Iterable[PluginIssue]) -> tuple[PluginIssue, ...]:
        return tuple(self._redact_issue(issue) for issue in issues)


class SyncExecutor(_ExecutorCore):
    """Blocking executor over a :class:`SyncTransport`."""

    def __init__(
        self,
        transport: SyncTransport,
        *,
        registry: OperationRegistry,
        base_url: str,
        chain: PluginChain | None = None,
        retry: RetryPolicy | None = None,
        timeout: Timeout | None = None,
        breaker: CircuitBreaker | None = None,
        clock: Clock = time.monotonic,
        sleep: Sleep = time.sleep,
        error_mapper: ErrorMapper | None = None,
        redact_secrets: Iterable[str | SecretStr] = (),
        validate_query: bool = False,
        validate_body: bool = True,
        retry_overrides: Mapping[str, RetryPolicy] | None = None,
        rand: Rand = random.random,
    ) -> None:
        super().__init__(
            registry=registry,
            base_url=base_url,
            chain=chain,
            retry=retry,
            timeout=timeout,
            breaker=breaker,
            clock=clock,
            error_mapper=error_mapper,
            redact_secrets=redact_secrets,
            validate_query=validate_query,
            validate_body=validate_body,
            retry_overrides=retry_overrides,
            rand=rand,
        )
        self._transport = transport
        self._sleep = sleep

    def execute(
        self,
        operation_id: str,
        *,
        path_params: Mapping[str, object] | None = None,
        query: Mapping[str, QueryValue] | None = None,
        body: BodyValue = None,
        headers: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
        request_id: str | None = None,
    ) -> OperationResult:
        operation = self._resolve(operation_id)
        ctx = self._context(
            operation,
            path_params=path_params,
            query=query,
            body=body,
            headers=headers,
            idempotency_key=idempotency_key,
            request_id=request_id,
        )
        prepared = self._setup_request(ctx, operation)
        probe = False
        if self._breaker is not None:
            try:
                probe = self._breaker.acquire()
            except TransportError as breaker_error:
                self._fail(
                    ctx,
                    self._mapper.transport(
                        str(breaker_error),
                        request_id=breaker_error.request_id or ctx.request_id,
                        retryable=False,
                    ),
                    attempts=0,
                    duration_ms=0.0,
                )
        try:
            started = self._clock()
            attempts = 0
            while True:
                attempts += 1
                try:
                    response = self._transport.send(prepared)
                except Exception as exc:
                    elapsed = self._clock() - started
                    error = self._transport_error(exc, operation, prepared)
                    decision = self._transport_decision(
                        operation, error, attempts=attempts, elapsed=elapsed
                    )
                    if decision.retry:
                        self._sleep(decision.delay or 0.0)
                        continue
                    if self._breaker is not None:
                        self._breaker.record_failure()
                    self._fail(ctx, error, attempts=attempts, duration_ms=elapsed * 1000)
                elapsed = self._clock() - started
                if 200 <= response.status_code < 300:
                    if self._breaker is not None:
                        self._breaker.record_success()
                    try:
                        data, replayed = self._map_success(operation, response)
                    except ClientError as mapping_error:
                        self._fail(
                            ctx, mapping_error, attempts=attempts, duration_ms=elapsed * 1000
                        )
                    return self._succeed(
                        ctx, operation, response, data, replayed, attempts, elapsed
                    )
                http_error = self._mapped_error_response(response)
                decision = self._retry_decision(
                    operation,
                    attempts=attempts,
                    elapsed=elapsed,
                    status=response.status_code,
                    retry_after=http_error.retry_after,
                )
                if decision.retry:
                    self._sleep(decision.delay or 0.0)
                    continue
                if self._breaker is not None:
                    self._breaker.record_status(response.status_code)
                self._fail(ctx, http_error, attempts=attempts, duration_ms=elapsed * 1000)
        finally:
            if probe and self._breaker is not None:
                self._breaker.release_probe()

    def _succeed(
        self,
        ctx: RequestContext,
        operation: Operation,
        response: RawResponse,
        data: ResultData,
        replayed: bool,
        attempts: int,
        elapsed: float,
    ) -> OperationResult:
        try:
            return self._succeed_response(
                ctx, operation, response, data, replayed, attempts, elapsed
            )
        except ClientError as response_error:
            self._fail(ctx, response_error, attempts=attempts, duration_ms=elapsed * 1000)
        except Exception as exc:
            self._fail(
                ctx,
                self._mapper.family.plugin(
                    f"response handling failed: {type(exc).__name__}: {exc}"
                ),
                attempts=attempts,
                duration_ms=elapsed * 1000,
            )

    def _succeed_response(
        self,
        ctx: RequestContext,
        operation: Operation,
        response: RawResponse,
        data: ResultData,
        replayed: bool,
        attempts: int,
        elapsed: float,
    ) -> OperationResult:
        request_id = response.request_id or _header(response.headers, "x-request-id")
        response_ctx = ResponseContext(
            operation=ctx.operation,
            status=response.status_code,
            headers=response.headers,
            request_id=request_id,
            attempts=attempts,
            duration_ms=elapsed * 1000,
            data=data,
            issues=list(self._redacted_issues(ctx.plugin_issues)),
            _defer_success=True,
        )
        self._chain.after_response(response_ctx)
        self._chain.after_success(response_ctx)
        return OperationResult(
            operation_id=operation.id,
            status=response.status_code,
            data=data,
            headers=dict(response.headers),
            request_id=request_id,
            attempts=attempts,
            replayed=replayed,
            plugin_issues=self._redacted_issues(response_ctx.plugin_issues),
        )


class AsyncExecutor(_ExecutorCore):
    """Awaitable executor over an :class:`AsyncTransport`; mirrors SyncExecutor."""

    def __init__(
        self,
        transport: AsyncTransport,
        *,
        registry: OperationRegistry,
        base_url: str,
        chain: PluginChain | None = None,
        retry: RetryPolicy | None = None,
        timeout: Timeout | None = None,
        breaker: CircuitBreaker | None = None,
        clock: Clock = time.monotonic,
        sleep: AsyncSleep = asyncio.sleep,
        error_mapper: ErrorMapper | None = None,
        redact_secrets: Iterable[str | SecretStr] = (),
        validate_query: bool = False,
        validate_body: bool = True,
        retry_overrides: Mapping[str, RetryPolicy] | None = None,
        rand: Rand = random.random,
    ) -> None:
        super().__init__(
            registry=registry,
            base_url=base_url,
            chain=chain,
            retry=retry,
            timeout=timeout,
            breaker=breaker,
            clock=clock,
            error_mapper=error_mapper,
            redact_secrets=redact_secrets,
            validate_query=validate_query,
            validate_body=validate_body,
            retry_overrides=retry_overrides,
            rand=rand,
        )
        self._transport = transport
        self._sleep = sleep

    async def execute(
        self,
        operation_id: str,
        *,
        path_params: Mapping[str, object] | None = None,
        query: Mapping[str, QueryValue] | None = None,
        body: BodyValue = None,
        headers: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
        request_id: str | None = None,
    ) -> OperationResult:
        operation = self._resolve(operation_id)
        ctx = self._context(
            operation,
            path_params=path_params,
            query=query,
            body=body,
            headers=headers,
            idempotency_key=idempotency_key,
            request_id=request_id,
        )
        prepared = await self._setup_request_async(ctx, operation)
        probe = False
        if self._breaker is not None:
            try:
                probe = self._breaker.acquire()
            except TransportError as breaker_error:
                self._fail(
                    ctx,
                    self._mapper.transport(
                        str(breaker_error),
                        request_id=breaker_error.request_id or ctx.request_id,
                        retryable=False,
                    ),
                    attempts=0,
                    duration_ms=0.0,
                )
        try:
            started = self._clock()
            attempts = 0
            while True:
                attempts += 1
                try:
                    response = await self._transport.send(prepared)
                except Exception as exc:
                    elapsed = self._clock() - started
                    error = self._transport_error(exc, operation, prepared)
                    decision = self._transport_decision(
                        operation, error, attempts=attempts, elapsed=elapsed
                    )
                    if decision.retry:
                        await self._sleep(decision.delay or 0.0)
                        continue
                    if self._breaker is not None:
                        self._breaker.record_failure()
                    self._fail(ctx, error, attempts=attempts, duration_ms=elapsed * 1000)
                elapsed = self._clock() - started
                if 200 <= response.status_code < 300:
                    if self._breaker is not None:
                        self._breaker.record_success()
                    try:
                        data, replayed = self._map_success(operation, response)
                    except ClientError as mapping_error:
                        self._fail(
                            ctx, mapping_error, attempts=attempts, duration_ms=elapsed * 1000
                        )
                    return self._succeed(
                        ctx, operation, response, data, replayed, attempts, elapsed
                    )
                http_error = self._mapped_error_response(response)
                decision = self._retry_decision(
                    operation,
                    attempts=attempts,
                    elapsed=elapsed,
                    status=response.status_code,
                    retry_after=http_error.retry_after,
                )
                if decision.retry:
                    await self._sleep(decision.delay or 0.0)
                    continue
                if self._breaker is not None:
                    self._breaker.record_status(response.status_code)
                self._fail(ctx, http_error, attempts=attempts, duration_ms=elapsed * 1000)
        finally:
            if probe and self._breaker is not None:
                self._breaker.release_probe()

    def _succeed(
        self,
        ctx: RequestContext,
        operation: Operation,
        response: RawResponse,
        data: ResultData,
        replayed: bool,
        attempts: int,
        elapsed: float,
    ) -> OperationResult:
        try:
            return self._succeed_response(
                ctx, operation, response, data, replayed, attempts, elapsed
            )
        except ClientError as response_error:
            self._fail(ctx, response_error, attempts=attempts, duration_ms=elapsed * 1000)
        except Exception as exc:
            self._fail(
                ctx,
                self._mapper.family.plugin(
                    f"response handling failed: {type(exc).__name__}: {exc}"
                ),
                attempts=attempts,
                duration_ms=elapsed * 1000,
            )

    def _succeed_response(
        self,
        ctx: RequestContext,
        operation: Operation,
        response: RawResponse,
        data: ResultData,
        replayed: bool,
        attempts: int,
        elapsed: float,
    ) -> OperationResult:
        request_id = response.request_id or _header(response.headers, "x-request-id")
        response_ctx = ResponseContext(
            operation=ctx.operation,
            status=response.status_code,
            headers=response.headers,
            request_id=request_id,
            attempts=attempts,
            duration_ms=elapsed * 1000,
            data=data,
            issues=list(self._redacted_issues(ctx.plugin_issues)),
            _defer_success=True,
        )
        self._chain.after_response(response_ctx)
        self._chain.after_success(response_ctx)
        return OperationResult(
            operation_id=operation.id,
            status=response.status_code,
            data=data,
            headers=dict(response.headers),
            request_id=request_id,
            attempts=attempts,
            replayed=replayed,
            plugin_issues=self._redacted_issues(response_ctx.plugin_issues),
        )
