"""Sync/async executor parity and async-only executor paths."""

from __future__ import annotations

import builtins

import pytest
from pydantic import BaseModel

from quoin_client.errors import (
    AuthenticationError,
    ConfigurationError,
    NetworkError,
    NotFoundError,
    PluginError,
    ResponseTooLargeError,
    ServerError,
    TimeoutError,
)
from quoin_client.executor import AsyncExecutor, CircuitBreaker, CircuitState, SyncExecutor
from quoin_client.plugins.base import (
    ErrorContext,
    Plugin,
    PluginChain,
    RequestContext,
    ResponseContext,
)
from quoin_client.plugins.builtin import CorrelationPlugin, IdempotencyPlugin, UrlGuardPlugin
from quoin_client.registry import (
    IdempotencySupport,
    Operation,
    OperationRegistry,
    ResponseKind,
    Scope,
)
from quoin_client.retry import RetryPolicy
from quoin_client.testing import (
    AsyncFakeSleeper,
    AsyncFakeTransport,
    FakeClock,
    FakeSleeper,
    FakeTransport,
    make_problem,
    make_response,
)

BASE = "https://api.example/api/v1"


class Item(BaseModel):
    id: str


class ItemCreate(BaseModel):
    name: str


def build_registry() -> OperationRegistry:
    return OperationRegistry(
        [
            Operation(
                id="items.get",
                method="GET",
                path="/items/{item_id}",
                resource="items",
                required_scope=Scope.READ,
                response_model=Item,
                path_params=("item_id",),
            ),
            Operation(
                id="items.create",
                method="POST",
                path="/items",
                resource="items",
                required_scope=Scope.WRITE,
                request_model=ItemCreate,
                response_model=Item,
                idempotency=IdempotencySupport.OPTIONAL,
            ),
            Operation(
                id="items.delete",
                method="DELETE",
                path="/items/{item_id}",
                resource="items",
                required_scope=Scope.WRITE,
                response_kind=ResponseKind.NO_CONTENT,
                path_params=("item_id",),
                retry_safe=True,
                retry_reason="idempotent delete",
            ),
        ]
    )


def _sync(responses: list[object], **kwargs: object) -> SyncExecutor:
    values: dict[str, object] = {
        "registry": build_registry(),
        "base_url": BASE,
        "retry": RetryPolicy(max_attempts=1),
    }
    values.update(kwargs)
    return SyncExecutor(FakeTransport(responses), **values)  # type: ignore[arg-type]


def _async(responses: list[object], **kwargs: object) -> AsyncExecutor:
    values: dict[str, object] = {
        "registry": build_registry(),
        "base_url": BASE,
        "retry": RetryPolicy(max_attempts=1),
    }
    values.update(kwargs)
    return AsyncExecutor(AsyncFakeTransport(responses), **values)  # type: ignore[arg-type]


async def test_success_parity() -> None:
    response = make_response(200, {"id": "a"}, headers={"x-request-id": "rid"})
    sync_transport = FakeTransport([response])
    async_transport = AsyncFakeTransport([response])
    chain = PluginChain.build([CorrelationPlugin(generator=lambda: "gen"), IdempotencyPlugin()])
    sync_executor = SyncExecutor(
        sync_transport,
        registry=build_registry(),
        base_url=BASE,
        chain=chain,
        retry=RetryPolicy(max_attempts=1),
    )
    async_executor = AsyncExecutor(
        async_transport,
        registry=build_registry(),
        base_url=BASE,
        chain=chain,
        retry=RetryPolicy(max_attempts=1),
    )
    sync_result = sync_executor.execute("items.get", path_params={"item_id": "a"})
    async_result = await async_executor.execute("items.get", path_params={"item_id": "a"})
    assert sync_result.operation_id == async_result.operation_id
    assert sync_result.status == async_result.status
    assert sync_result.data == async_result.data
    assert sync_result.attempts == async_result.attempts
    assert sync_result.request_id == async_result.request_id == "rid"
    assert sync_result.headers == async_result.headers
    assert sync_result.plugin_issues == async_result.plugin_issues
    sync_request = sync_transport.requests[0]
    async_request = async_transport.requests[0]
    assert sync_request.url == async_request.url
    assert dict(sync_request.headers) == dict(async_request.headers)
    assert sync_request.content == async_request.content


async def test_error_parity() -> None:
    response = make_problem(401, code="authentication_failed", request_id="req-1")
    with pytest.raises(AuthenticationError) as sync_error:
        _sync([response]).execute("items.get", path_params={"item_id": "a"})
    with pytest.raises(AuthenticationError) as async_error:
        await _async([response]).execute("items.get", path_params={"item_id": "a"})
    assert type(sync_error.value) is type(async_error.value)
    assert sync_error.value.code == async_error.value.code
    assert sync_error.value.request_id == async_error.value.request_id
    assert sync_error.value.status == async_error.value.status


async def test_retry_parity_with_deterministic_clock_and_sleeper() -> None:
    responses = [make_problem(503, code="busy"), make_response(200, {"id": "a"})]
    sync_clock = FakeClock()
    sync_sleeper = FakeSleeper(sync_clock)
    async_clock = FakeClock()
    async_sleeper = AsyncFakeSleeper(async_clock)
    policy = RetryPolicy(max_attempts=2, base=1.0, cap=1.0, max_elapsed=10.0)
    sync_result = _sync(
        responses,
        retry=policy,
        clock=sync_clock,
        sleep=sync_sleeper,
        rand=lambda: 0.5,
    ).execute("items.get", path_params={"item_id": "a"})
    async_result = await _async(
        responses,
        retry=policy,
        clock=async_clock,
        sleep=async_sleeper,
        rand=lambda: 0.5,
    ).execute("items.get", path_params={"item_id": "a"})
    assert sync_result.attempts == async_result.attempts == 2
    assert sync_result.data == async_result.data
    assert sync_sleeper.sleeps == async_sleeper.sleeps == [0.5]
    assert sync_clock.now == async_clock.now == 0.5


async def test_async_transport_error_classification_and_no_retry_for_unsafe() -> None:
    timeout_executor = _async([builtins.TimeoutError("slow")])
    with pytest.raises(TimeoutError):
        await timeout_executor.execute("items.get", path_params={"item_id": "a"})
    network_executor = _async([ConnectionError("reset")])
    with pytest.raises(NetworkError):
        await network_executor.execute("items.get", path_params={"item_id": "a"})
    oversized = _async([ResponseTooLargeError("too large")])
    with pytest.raises(ResponseTooLargeError):
        await oversized.execute("items.get", path_params={"item_id": "a"})
    unsafe_transport = AsyncFakeTransport([ConnectionError("reset")])
    unsafe_executor = AsyncExecutor(
        unsafe_transport,
        registry=build_registry(),
        base_url=BASE,
        retry=RetryPolicy(max_attempts=3, base=0.001, cap=0.001),
        sleep=AsyncFakeSleeper(),
    )
    with pytest.raises(NetworkError):
        await unsafe_executor.execute("items.create", body={"name": "A"})
    assert len(unsafe_transport.requests) == 1
    non_retryable_transport = AsyncFakeTransport([NetworkError("permanent", retryable=False)])
    non_retryable_executor = AsyncExecutor(
        non_retryable_transport,
        registry=build_registry(),
        base_url=BASE,
        retry=RetryPolicy(max_attempts=3, base=0.001, cap=0.001),
        sleep=AsyncFakeSleeper(),
    )
    with pytest.raises(NetworkError):
        await non_retryable_executor.execute("items.get", path_params={"item_id": "a"})
    assert len(non_retryable_transport.requests) == 1
    unsafe_503 = _async(
        [make_problem(503, code="busy")],
        retry=RetryPolicy(max_attempts=2, base=0.001, cap=0.001),
        sleep=AsyncFakeSleeper(),
    )
    with pytest.raises(ServerError):
        await unsafe_503.execute("items.create", body={"name": "A"})


async def test_async_retries_transport_errors_and_mapping_errors() -> None:
    retrying = _async(
        [ConnectionError("reset"), make_response(200, {"id": "a"})],
        retry=RetryPolicy(max_attempts=2, base=0.001, cap=0.001),
        sleep=AsyncFakeSleeper(),
    )
    result = await retrying.execute("items.get", path_params={"item_id": "a"})
    assert result.attempts == 2
    from quoin_client.errors import ProtocolError

    mapping_error = _async([make_response(200, {"missing": "id"})])
    with pytest.raises(ProtocolError):
        await mapping_error.execute("items.get", path_params={"item_id": "a"})
    retry_safe = _async(
        [ConnectionError("reset"), make_response(204)],
        retry=RetryPolicy(max_attempts=2, base=0.001, cap=0.001),
        sleep=AsyncFakeSleeper(),
    )
    assert (await retry_safe.execute("items.delete", path_params={"item_id": "a"})).attempts == 2


async def test_async_retry_after_and_retry_safe_delete() -> None:
    clock = FakeClock()
    sleeper = AsyncFakeSleeper(clock)
    executor = _async(
        [
            make_problem(429, code="slow_down", headers={"Retry-After": "300"}),
            make_response(200, {"id": "a"}),
        ],
        retry=RetryPolicy(max_attempts=2, retry_after_cap=10.0, max_elapsed=100.0),
        clock=clock,
        sleep=sleeper,
    )
    result = await executor.execute("items.get", path_params={"item_id": "a"})
    assert result.attempts == 2
    assert sleeper.sleeps == [10.0]
    delete = _async(
        [make_problem(502, code="bad_gateway"), make_response(204)],
        retry=RetryPolicy(max_attempts=2, base=0.001, cap=0.001),
        sleep=AsyncFakeSleeper(),
    )
    assert (await delete.execute("items.delete", path_params={"item_id": "a"})).attempts == 2


async def test_async_validation_and_plugin_paths() -> None:
    with pytest.raises(ConfigurationError):
        await _async([]).execute("items.get", path_params={"item_id": "a"}, body={"x": 1})
    with pytest.raises(ConfigurationError):
        await _async([]).execute("items.create")
    strict = _async([], validate_query=True)
    with pytest.raises(ConfigurationError):
        await strict.execute("items.get", path_params={"item_id": "a"}, query={"bad": 1})

    class BestEffort(Plugin):
        id = "best"
        best_effort = True

        def before_request(self, ctx: RequestContext) -> None:
            raise RuntimeError("nope")

        def after_success(self, ctx: ResponseContext) -> None:
            raise RuntimeError("nope2")

    result = await _async(
        [make_response(200, {"id": "a"})], chain=PluginChain.build([BestEffort()])
    ).execute("items.get", path_params={"item_id": "a"})
    assert len(result.plugin_issues) == 2

    class BrokenSuccess(Plugin):
        id = "broken-success"

        def after_success(self, ctx: ResponseContext) -> None:
            raise RuntimeError("boom")

    with pytest.raises(PluginError):
        await _async(
            [make_response(200, {"id": "a"})], chain=PluginChain.build([BrokenSuccess()])
        ).execute("items.get", path_params={"item_id": "a"})

    class BrokenSetup(Plugin):
        id = "broken-setup"

        def before_request(self, ctx: RequestContext) -> None:
            raise RuntimeError("boom")

    with pytest.raises(PluginError):
        await _async([], chain=PluginChain.build([BrokenSetup()])).execute(
            "items.get", path_params={"item_id": "a"}
        )

    class Typed(Plugin):
        id = "typed"

        def before_request(self, ctx: RequestContext) -> None:
            raise ConfigurationError("typed")

    with pytest.raises(ConfigurationError):
        await _async([], chain=PluginChain.build([Typed()])).execute(
            "items.get", path_params={"item_id": "a"}
        )


async def test_async_error_hooks_see_errors_and_redaction() -> None:
    seen: list[int] = []
    secret = "app_secret_token_12345"

    class Observer(Plugin):
        id = "observer"

        def on_error(self, ctx: ErrorContext) -> None:
            seen.append(ctx.attempts)
            ctx.add_detail("trace", f"secret {secret}")

    executor = _async(
        [make_problem(404, code="missing", detail=f"no {secret}")],
        chain=PluginChain.build([Observer()]),
        redact_secrets=[secret],
    )
    with pytest.raises(NotFoundError) as caught:
        await executor.execute("items.get", path_params={"item_id": "a"})
    assert seen == [1]
    assert secret not in str(caught.value)
    notes = getattr(caught.value, "__notes__", [])
    assert all(secret not in note for note in notes)


async def test_async_circuit_breaker_paths() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, recovery_timeout=5.0, clock=clock)
    executor = _async(
        [make_problem(503, code="busy"), make_response(200, {"id": "b"})],
        breaker=breaker,
    )
    with pytest.raises(ServerError):
        await executor.execute("items.get", path_params={"item_id": "a"})
    assert breaker.state is CircuitState.OPEN
    with pytest.raises(NetworkError, match="circuit breaker is open"):
        await executor.execute("items.get", path_params={"item_id": "a"})
    clock.advance(5.0)
    assert breaker.state is CircuitState.HALF_OPEN
    result = await executor.execute("items.get", path_params={"item_id": "a"})
    assert isinstance(result.data, Item)
    assert breaker.state is CircuitState.CLOSED


async def test_async_only_plugin_requires_async_executor() -> None:
    class AsyncOnlyHeader(Plugin):
        id = "async-only-header"

        async def before_request_async(self, ctx: RequestContext) -> None:
            ctx.headers.set("X-Async-Only", "1")

    async_transport = AsyncFakeTransport([make_response(200, {"id": "a"})])
    async_executor = AsyncExecutor(
        async_transport,
        registry=build_registry(),
        base_url=BASE,
        chain=PluginChain.build([AsyncOnlyHeader()]),
        retry=RetryPolicy(max_attempts=1),
    )
    await async_executor.execute("items.get", path_params={"item_id": "a"})
    assert async_transport.requests[0].headers["X-Async-Only"] == "1"

    sync_transport = FakeTransport([make_response(200, {"id": "a"})])
    sync_executor = SyncExecutor(
        sync_transport,
        registry=build_registry(),
        base_url=BASE,
        chain=PluginChain.build([AsyncOnlyHeader()]),
        retry=RetryPolicy(max_attempts=1),
    )
    with pytest.raises(ConfigurationError, match="before_request_async"):
        sync_executor.execute("items.get", path_params={"item_id": "a"})
    assert sync_transport.requests == []


async def test_async_executor_uses_url_guard_async_resolver_and_cache() -> None:
    clock = FakeClock()
    calls: list[str] = []

    async def async_resolver(host: str) -> tuple[str, ...]:
        calls.append(host)
        return ("93.184.216.34",)

    guard = UrlGuardPlugin(
        BASE,
        async_resolver=async_resolver,
        cache_ttl=60.0,
        clock=clock,
    )
    transport = AsyncFakeTransport(
        [make_response(200, {"id": "a"}), make_response(200, {"id": "b"})]
    )
    executor = AsyncExecutor(
        transport,
        registry=build_registry(),
        base_url=BASE,
        chain=PluginChain.build([guard]),
        retry=RetryPolicy(max_attempts=1),
    )
    first = await executor.execute("items.get", path_params={"item_id": "a"})
    second = await executor.execute("items.get", path_params={"item_id": "b"})
    assert isinstance(first.data, Item)
    assert isinstance(second.data, Item)
    assert calls == ["api.example"]
    assert len(transport.requests) == 2


async def test_async_executor_rejects_url_guard_off_origin() -> None:
    async def async_resolver(host: str) -> tuple[str, ...]:
        return ("93.184.216.34",)

    guard = UrlGuardPlugin(BASE, async_resolver=async_resolver)
    transport = AsyncFakeTransport([make_response(200, {"id": "a"})])
    executor = AsyncExecutor(
        transport,
        registry=build_registry(),
        base_url=BASE,
        chain=PluginChain.build([guard]),
        retry=RetryPolicy(max_attempts=1),
    )
    result = await executor.execute("items.get", path_params={"item_id": "a"})
    assert isinstance(result.data, Item)

    with pytest.raises(ConfigurationError, match="leaves the configured origin"):
        guard.validate_url("https://evil.example/api/v1/items")
    with pytest.raises(ConfigurationError, match="leaves the configured origin"):
        await guard.validate_url_async("https://evil.example/api/v1/items")


async def test_async_circuit_breaker_records_transport_failure_and_4xx() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0, clock=clock)
    executor = _async(
        [ConnectionError("reset"), make_problem(404, code="missing")],
        breaker=breaker,
    )
    with pytest.raises(NetworkError):
        await executor.execute("items.get", path_params={"item_id": "a"})
    with pytest.raises(NotFoundError):
        await executor.execute("items.get", path_params={"item_id": "a"})
    assert breaker.state is CircuitState.CLOSED
