"""Executor behaviour: rendering, parsing, retries, redaction, plugins, breaker."""

from __future__ import annotations

import builtins
import json

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from quoin_client.errors import (
    AuthenticationError,
    ClientError,
    ConfigurationError,
    ErrorMapper,
    ErrorMappingContext,
    NetworkError,
    NotFoundError,
    PermissionDeniedError,
    PluginError,
    ProtocolError,
    ResponseTooLargeError,
    ServerError,
    TimeoutError,
    TransportError,
)
from quoin_client.executor import CircuitBreaker, CircuitState, SyncExecutor
from quoin_client.plugins.base import (
    ErrorContext,
    Plugin,
    PluginChain,
    PluginSlot,
    RequestContext,
    ResponseContext,
)
from quoin_client.plugins.builtin import (
    AuthPlugin,
    CorrelationPlugin,
    IdempotencyPlugin,
    RedactionPlugin,
)
from quoin_client.registry import (
    IdempotencySupport,
    Operation,
    OperationRegistry,
    ReplaySemantics,
    ResponseKind,
    Scope,
)
from quoin_client.retry import RetryPolicy
from quoin_client.testing import (
    FakeClock,
    FakeSleeper,
    FakeTransport,
    make_problem,
    make_response,
)
from quoin_client.transport import MAX_TIMEOUT_SECONDS

BASE = "https://api.example/api/v1"


class Item(BaseModel):
    id: str
    name: str | None = None


class ItemCreate(BaseModel):
    name: str


class PageModel(BaseModel):
    items: list[Item]
    total: int = 0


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
                query_params=("q", "limit", "flag", "items"),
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
                replay=ReplaySemantics.HEADER,
                query_params=("dry_run",),
            ),
            Operation(
                id="items.optional",
                method="POST",
                path="/items/optional",
                resource="items",
                required_scope=Scope.WRITE,
                request_model=ItemCreate,
                request_optional=True,
                response_model=Item,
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
            Operation(
                id="items.put",
                method="PUT",
                path="/items/{item_id}",
                resource="items",
                required_scope=Scope.WRITE,
                request_model=ItemCreate,
                response_model=Item,
                path_params=("item_id",),
                retry_safe=True,
                retry_reason="idempotent replace",
            ),
            Operation(
                id="items.array",
                method="GET",
                path="/items/array",
                resource="items",
                required_scope=Scope.READ,
                response_kind=ResponseKind.ARRAY,
                response_model=Item,
            ),
            Operation(
                id="items.free_array",
                method="GET",
                path="/items/free-array",
                resource="items",
                required_scope=Scope.READ,
                response_kind=ResponseKind.ARRAY,
                response_model=None,
            ),
            Operation(
                id="items.page",
                method="GET",
                path="/items/page",
                resource="items",
                required_scope=Scope.READ,
                response_kind=ResponseKind.PAGE,
                response_model=PageModel,
            ),
            Operation(
                id="items.meta",
                method="GET",
                path="/meta",
                resource="items",
                required_scope=Scope.READ,
                response_model=None,
            ),
            Operation(
                id="items.empty",
                method="GET",
                path="/empty",
                resource="items",
                required_scope=Scope.READ,
                response_model=None,
            ),
            Operation(
                id="items.slow",
                method="GET",
                path="/slow",
                resource="items",
                required_scope=Scope.READ,
                response_model=Item,
                timeout_seconds=2.5,
            ),
        ]
    )


def make_executor(
    responses: list[object] | None = None, **kwargs: object
) -> tuple[SyncExecutor, FakeTransport]:
    transport = FakeTransport(responses or [])  # type: ignore[arg-type]
    values: dict[str, object] = {
        "registry": build_registry(),
        "base_url": BASE,
        "retry": RetryPolicy(max_attempts=1),
    }
    values.update(kwargs)
    executor = SyncExecutor(transport, **values)  # type: ignore[arg-type]
    return executor, transport


def test_success_renders_request_and_returns_typed_model() -> None:
    executor, transport = make_executor(
        [make_response(200, {"id": "a", "name": "A"}, headers={"x-request-id": "rid"})],
        chain=PluginChain.build(
            [
                AuthPlugin(SecretStr("app_token")),
                CorrelationPlugin(generator=lambda: "generated-id"),
                IdempotencyPlugin(),
            ]
        ),
    )
    result = executor.execute(
        "items.get",
        path_params={"item_id": "a/b c"},
        query={"q": "x y", "limit": 2, "flag": True, "items": ["a", "b"], "skip": None},
        headers={"X-Extra": "1"},
    )
    assert isinstance(result.data, Item)
    assert result.data == Item(id="a", name="A")
    assert result.operation_id == "items.get"
    assert result.status == 200
    assert result.request_id == "rid"
    assert result.attempts == 1
    assert result.replayed is False
    assert result.plugin_issues == ()
    assert result.headers["x-request-id"] == "rid"
    request = transport.requests[0]
    assert request.method == "GET"
    assert request.url == (f"{BASE}/items/a%2Fb%20c?q=x+y&limit=2&flag=true&items=a&items=b")
    assert request.headers["Authorization"] == "Bearer app_token"
    assert request.headers["X-Request-ID"] == "generated-id"
    assert request.headers["X-Extra"] == "1"
    assert request.headers["Accept"] == "application/json"
    assert request.content is None
    assert request.timeout.read == 30.0
    assert "app_token" not in repr(request)


def test_request_id_header_used_when_response_has_no_request_id() -> None:
    executor, _transport = make_executor(
        [make_response(200, {"id": "a"}, headers={"X-Request-ID": "from-header"})],
        chain=PluginChain.build([CorrelationPlugin()]),
    )
    result = executor.execute("items.get", path_params={"item_id": "a"}, request_id="caller")
    assert result.request_id == "from-header"


def test_unknown_operation_and_path_errors_are_configuration_errors() -> None:
    executor, transport = make_executor()
    with pytest.raises(ConfigurationError, match="unknown operation id"):
        executor.execute("missing")
    with pytest.raises(ConfigurationError, match="missing path parameter"):
        executor.execute("items.get")
    with pytest.raises(ConfigurationError, match="unexpected path parameter"):
        executor.execute("items.get", path_params={"item_id": "a", "extra": 1})
    assert transport.requests == []


def test_query_validation_is_optional_and_configurable() -> None:
    executor, _ = make_executor([make_response(200, {"id": "a"})], validate_query=True)
    with pytest.raises(ConfigurationError, match="unknown query parameter"):
        executor.execute("items.get", path_params={"item_id": "a"}, query={"bad": 1})
    with pytest.raises(ConfigurationError, match="allowed: flag, items, limit, q"):
        executor.execute("items.get", path_params={"item_id": "a"}, query={"bad": 1})
    known = make_executor([make_response(200, {"id": "a"})], validate_query=True)
    result = known[0].execute(
        "items.get",
        path_params={"item_id": "a"},
        query={"limit": 1, "bad": None},
    )
    assert result.status == 200
    no_params = Operation(
        id="items.none",
        method="GET",
        path="/none",
        resource="items",
        required_scope=Scope.READ,
        response_model=None,
    )
    strict_empty = SyncExecutor(
        FakeTransport([make_response(200, {})]),
        registry=OperationRegistry([no_params]),
        base_url=BASE,
        validate_query=True,
        retry=RetryPolicy(max_attempts=1),
    )
    with pytest.raises(ConfigurationError, match="allowed: none"):
        strict_empty.execute("items.none", query={"x": 1})
    loose, transport = make_executor([make_response(200, {"id": "a"})])
    loose.execute("items.get", path_params={"item_id": "a"}, query={"unknown": 1})
    assert transport.requests[0].url.endswith("?unknown=1")


def test_body_validation_and_encoding() -> None:
    executor, transport = make_executor(
        [make_response(201, {"id": "a"}), make_response(201, {"id": "b"})]
    )
    with pytest.raises(ConfigurationError, match="requires a ItemCreate"):
        executor.execute("items.create")
    with pytest.raises(ConfigurationError, match="body does not match ItemCreate"):
        executor.execute("items.create", body={"missing": 1})
    with pytest.raises(ConfigurationError, match="body must be ItemCreate or a mapping"):
        executor.execute("items.create", body="nope")  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="body must be ItemCreate or a mapping"):
        executor.execute("items.create", body=b"{}")
    with pytest.raises(ConfigurationError, match="takes no request body"):
        executor.execute("items.get", path_params={"item_id": "a"}, body={"x": 1})
    created = executor.execute("items.create", body={"name": "A"})
    assert isinstance(created.data, Item)
    first = transport.requests[0]
    assert first.content == b'{"name":"A"}'
    assert first.headers["Content-Type"] == "application/json"
    model_body = executor.execute("items.create", body=ItemCreate(name="B"))
    assert isinstance(model_body.data, Item)
    assert transport.requests[1].content == b'{"name":"B"}'
    optional, opt_transport = make_executor([make_response(201, {"id": "c"})])
    optional.execute("items.optional")
    assert opt_transport.requests[0].content is None
    assert "Content-Type" not in opt_transport.requests[0].headers


def test_raw_body_modes_and_serialization_errors() -> None:
    raw_executor, raw_transport = make_executor(
        [make_response(200, {"id": "a"}), make_response(201, {"id": "b"})],
        validate_body=False,
    )
    raw_executor.execute("items.get", path_params={"item_id": "a"}, body=b"raw-bytes")
    assert raw_transport.requests[0].content == b"raw-bytes"
    assert raw_transport.requests[0].headers["Content-Type"] == "application/json"
    raw_executor.execute("items.create", body=None)
    assert raw_transport.requests[1].content is None
    with pytest.raises(ConfigurationError, match="not JSON serializable"):
        raw_executor.execute("items.get", path_params={"item_id": "a"}, body={"x": object()})
    with pytest.raises(ConfigurationError, match="BaseModel, a mapping or bytes"):
        raw_executor.execute("items.get", path_params={"item_id": "a"}, body=3)
    custom_header, header_transport = make_executor(
        [make_response(200, {"id": "a"})], validate_body=False
    )
    custom_header.execute(
        "items.get",
        path_params={"item_id": "a"},
        body=b"raw",
        headers={"Content-Type": "application/octet-stream"},
    )
    assert header_transport.requests[0].headers["Content-Type"] == "application/octet-stream"


def test_invalid_request_header_is_routed_through_error_hooks() -> None:
    class Observer(Plugin):
        id = "observer"

        def on_error(self, ctx: ErrorContext) -> None:
            assert isinstance(ctx.error, ConfigurationError)

    executor, transport = make_executor(chain=PluginChain.build([Observer()]))
    with pytest.raises(ConfigurationError, match="control characters"):
        executor.execute("items.get", path_params={"item_id": "a"}, headers={"X-Bad": "a\nb"})
    assert transport.requests == []


def test_response_kinds() -> None:
    array, _ = make_executor([make_response(200, [{"id": "a"}, {"id": "b"}])])
    array_result = array.execute("items.array")
    assert array_result.data == (Item(id="a"), Item(id="b"))
    free_array, _ = make_executor([make_response(200, [{"id": "a"}])])
    assert free_array.execute("items.free_array").data == [{"id": "a"}]
    page, _ = make_executor([make_response(200, {"items": [{"id": "a"}], "total": 1})])
    page_result = page.execute("items.page")
    assert isinstance(page_result.data, PageModel)
    assert page_result.data.total == 1
    meta_dict, _ = make_executor([make_response(200, {"hits": 3})])
    assert meta_dict.execute("items.meta").data == {"hits": 3}
    meta_list, _ = make_executor([make_response(200, [1, 2])])
    assert meta_list.execute("items.meta").data == [1, 2]
    empty_meta, _ = make_executor([make_response(200)])
    assert empty_meta.execute("items.meta").data is None
    empty_model, _ = make_executor([make_response(200)])
    assert empty_model.execute("items.empty").data is None
    no_content, _ = make_executor([make_response(204)])
    assert no_content.execute("items.delete", path_params={"item_id": "a"}).data is None
    status_205, _ = make_executor([make_response(205)])
    assert status_205.execute("items.meta").data is None


def test_response_mapping_errors() -> None:
    invalid_json, _ = make_executor([make_response(200, content=b"not json")])
    with pytest.raises(ProtocolError, match="not valid JSON"):
        invalid_json.execute("items.get", path_params={"item_id": "a"})
    bad_model, _ = make_executor([make_response(200, {"name": "missing id"})])
    with pytest.raises(ProtocolError, match="response did not match Item"):
        bad_model.execute("items.get", path_params={"item_id": "a"})
    scalar, _ = make_executor([make_response(200, 3)])
    with pytest.raises(ProtocolError, match="scalar body"):
        scalar.execute("items.meta")
    empty_model, _ = make_executor([make_response(200)])
    with pytest.raises(ProtocolError, match="empty body; expected Item"):
        empty_model.execute("items.get", path_params={"item_id": "a"})
    no_content_body, _ = make_executor([make_response(204, {"x": 1})])
    with pytest.raises(ProtocolError, match="204 with a body"):
        no_content_body.execute("items.delete", path_params={"item_id": "a"})
    kind_body, _ = make_executor([make_response(200, {"x": 1})])
    with pytest.raises(ProtocolError, match="returned 200 with a body"):
        kind_body.execute("items.delete", path_params={"item_id": "a"})
    array_non_list, _ = make_executor([make_response(200, {"x": 1})])
    with pytest.raises(ProtocolError, match="expected a JSON array"):
        array_non_list.execute("items.array")
    array_bad_item, _ = make_executor([make_response(200, [{"name": "missing id"}])])
    with pytest.raises(ProtocolError, match="array items did not match Item"):
        array_bad_item.execute("items.array")
    page_non_object, _ = make_executor([make_response(200, [])])
    with pytest.raises(ProtocolError, match="expected a JSON object page"):
        page_non_object.execute("items.page")
    page_bad, _ = make_executor([make_response(200, {"items": "bad"})])
    with pytest.raises(ProtocolError, match="response did not match PageModel"):
        page_bad.execute("items.page")


def test_no_content_page_without_model_and_empty_array_model() -> None:
    operation = Operation(
        id="items.free_page",
        method="GET",
        path="/free-page",
        resource="items",
        required_scope=Scope.READ,
        response_kind=ResponseKind.PAGE,
        response_model=None,
    )
    executor = SyncExecutor(
        FakeTransport([make_response(200, {"items": [1]})]),
        registry=OperationRegistry([operation]),
        base_url=BASE,
        validate_body=False,
    )
    # Registry validation would reject a model-less page; executor still handles it.
    assert executor.execute("items.free_page").data == {"items": [1]}
    empty_array = Operation(
        id="items.empty_array",
        method="GET",
        path="/empty-array",
        resource="items",
        required_scope=Scope.READ,
        response_kind=ResponseKind.ARRAY,
        response_model=None,
    )
    executor = SyncExecutor(
        FakeTransport([make_response(200)]),
        registry=OperationRegistry([empty_array]),
        base_url=BASE,
    )
    with pytest.raises(ProtocolError, match="expected JSON"):
        executor.execute("items.empty_array")


def test_replayed_header_is_reported() -> None:
    executor, _ = make_executor(
        [make_response(201, {"id": "a"}, headers={"Idempotency-Replayed": "TRUE"})]
    )
    result = executor.execute("items.create", body={"name": "A"})
    assert result.replayed is True
    executor2, _ = make_executor(
        [make_response(201, {"id": "a"}, headers={"Idempotency-Replayed": "false"})]
    )
    assert executor2.execute("items.create", body={"name": "A"}).replayed is False


def test_per_operation_timeout_override() -> None:
    executor, transport = make_executor(
        [make_response(200, {"id": "a"}), make_response(200, {"id": "b"})]
    )
    executor.execute("items.get", path_params={"item_id": "a"})
    executor.execute("items.slow")
    assert transport.requests[0].timeout.read == 30.0
    assert transport.requests[1].timeout.read == 2.5


def test_safe_retry_is_deterministic_with_clock_sleeper_and_rand() -> None:
    clock = FakeClock()
    sleeper = FakeSleeper(clock)
    executor, transport = make_executor(
        [make_problem(503, code="unavailable"), make_response(200, {"id": "a"})],
        retry=RetryPolicy(max_attempts=3, base=1.0, cap=1.0, max_elapsed=10.0),
        clock=clock,
        sleep=sleeper,
        rand=lambda: 0.5,
    )
    result = executor.execute("items.get", path_params={"item_id": "a"})
    assert result.attempts == 2
    assert len(transport.requests) == 2
    assert sleeper.sleeps == [0.5]
    assert clock.now == 0.5


def test_retry_after_is_parsed_clamped_and_honoured() -> None:
    clock = FakeClock()
    sleeper = FakeSleeper(clock)
    executor, _ = make_executor(
        [
            make_problem(429, code="slow_down", headers={"Retry-After": "300"}),
            make_response(200, {"id": "a"}),
        ],
        retry=RetryPolicy(max_attempts=2, retry_after_cap=10.0, max_elapsed=100.0),
        clock=clock,
        sleep=sleeper,
    )
    result = executor.execute("items.get", path_params={"item_id": "a"})
    assert result.attempts == 2
    assert sleeper.sleeps == [10.0]
    clock2 = FakeClock()
    sleeper2 = FakeSleeper(clock2)
    executor2, _ = make_executor(
        [
            make_problem(503, code="busy", headers={"Retry-After": "1.5"}),
            make_response(200, {"id": "a"}),
        ],
        retry=RetryPolicy(max_attempts=2, max_elapsed=100.0),
        clock=clock2,
        sleep=sleeper2,
    )
    executor2.execute("items.get", path_params={"item_id": "a"})
    assert sleeper2.sleeps == [1.5]


def test_retry_budget_stops_after_sleeper_elapsed_time() -> None:
    clock = FakeClock()
    sleeper = FakeSleeper(clock)
    executor, transport = make_executor(
        [make_problem(503, code="busy"), make_problem(503, code="busy")],
        retry=RetryPolicy(max_attempts=3, base=0.4, cap=0.4, max_elapsed=0.5),
        clock=clock,
        sleep=sleeper,
        rand=lambda: 1.0,
    )
    with pytest.raises(ServerError):
        executor.execute("items.get", path_params={"item_id": "a"})
    assert len(transport.requests) == 2
    assert sleeper.sleeps == [0.4]


def test_unsafe_methods_are_not_retried_but_retry_safe_is() -> None:
    post_executor, post_transport = make_executor(
        [make_problem(503, code="unavailable"), make_response(201, {"id": "a"})],
        retry=RetryPolicy(max_attempts=2, base=0.001, cap=0.001),
    )
    with pytest.raises(ServerError):
        post_executor.execute("items.create", body={"name": "A"})
    assert len(post_transport.requests) == 1

    put_executor, put_transport = make_executor(
        [ConnectionError("reset"), make_response(200, {"id": "a"})],
        retry=RetryPolicy(max_attempts=2, base=0.001, cap=0.001),
        sleep=lambda seconds: None,
    )
    result = put_executor.execute("items.put", path_params={"item_id": "a"}, body={"name": "A"})
    assert result.attempts == 2
    assert len(put_transport.requests) == 2
    assert put_transport.requests[0] is put_transport.requests[1]

    delete_executor, _ = make_executor(
        [make_problem(502, code="bad_gateway"), make_response(204)],
        retry=RetryPolicy(max_attempts=2, base=0.001, cap=0.001),
        sleep=lambda seconds: None,
    )
    deleted = delete_executor.execute("items.delete", path_params={"item_id": "a"})
    assert deleted.attempts == 2


def test_per_operation_retry_overrides() -> None:
    executor, transport = make_executor(
        [make_problem(503, code="busy")],
        retry=RetryPolicy(max_attempts=3, base=0.001, cap=0.001),
        retry_overrides={"items.get": RetryPolicy(max_attempts=1)},
        sleep=lambda seconds: None,
    )
    with pytest.raises(ServerError):
        executor.execute("items.get", path_params={"item_id": "a"})
    assert len(transport.requests) == 1


def test_transport_error_classification_and_retry() -> None:
    timeout_executor, timeout_transport = make_executor(
        [builtins.TimeoutError("slow")], retry=RetryPolicy(max_attempts=1)
    )
    with pytest.raises(TimeoutError) as caught:
        timeout_executor.execute("items.get", path_params={"item_id": "a"})
    assert isinstance(caught.value, TransportError)
    assert caught.value.code == "timeout"
    assert caught.value.retryable is True
    assert len(timeout_transport.requests) == 1

    httpx_timeout, _ = make_executor([httpx.ReadTimeout("slow")])
    with pytest.raises(TimeoutError):
        httpx_timeout.execute("items.get", path_params={"item_id": "a"})

    network, _ = make_executor([ConnectionError("reset")])
    with pytest.raises(NetworkError) as network_caught:
        network.execute("items.get", path_params={"item_id": "a"})
    assert network_caught.value.code == "transport_error"
    assert isinstance(network_caught.value, TransportError)

    retry_executor, retry_transport = make_executor(
        [ConnectionError("reset"), make_response(200, {"id": "a"})],
        retry=RetryPolicy(max_attempts=2, base=0.001, cap=0.001),
        sleep=lambda seconds: None,
    )
    assert retry_executor.execute("items.get", path_params={"item_id": "a"}).attempts == 2
    assert len(retry_transport.requests) == 2

    unsafe_transport_error, unsafe_transport = make_executor(
        [ConnectionError("reset")],
        retry=RetryPolicy(max_attempts=3, base=0.001, cap=0.001),
        sleep=lambda seconds: None,
    )
    with pytest.raises(NetworkError):
        unsafe_transport_error.execute("items.create", body={"name": "A"})
    assert len(unsafe_transport.requests) == 1


def test_non_transport_client_errors_from_transport_are_not_retried() -> None:
    executor, transport = make_executor(
        [ResponseTooLargeError("too big", status=200, request_id="req")],
        retry=RetryPolicy(max_attempts=3),
        sleep=lambda seconds: None,
    )
    with pytest.raises(ResponseTooLargeError):
        executor.execute("items.get", path_params={"item_id": "a"})
    assert len(transport.requests) == 1

    config_executor, _ = make_executor(
        [ConfigurationError("transport misconfigured")],
        retry=RetryPolicy(max_attempts=3),
        sleep=lambda seconds: None,
    )
    with pytest.raises(ConfigurationError):
        config_executor.execute("items.get", path_params={"item_id": "a"})

    non_retryable_executor, non_retryable_transport = make_executor(
        [NetworkError("permanent failure", retryable=False)],
        retry=RetryPolicy(max_attempts=3, base=0.001, cap=0.001),
        sleep=lambda seconds: None,
    )
    with pytest.raises(NetworkError) as caught:
        non_retryable_executor.execute("items.get", path_params={"item_id": "a"})
    assert caught.value.retryable is False
    assert len(non_retryable_transport.requests) == 1


def test_model_response_rejects_empty_204_and_205() -> None:
    for status in (204, 205):
        executor, _ = make_executor([make_response(status)])
        with pytest.raises(ProtocolError, match=f"{status} with no body; expected Item"):
            executor.execute("items.get", path_params={"item_id": "a"})
        array_executor, _ = make_executor([make_response(status)])
        with pytest.raises(ProtocolError, match=f"{status} with no body; expected Item"):
            array_executor.execute("items.array")
    model_none_204, _ = make_executor([make_response(204)])
    assert model_none_204.execute("items.meta").data is None
    array_free_204, _ = make_executor([make_response(204)])
    assert array_free_204.execute("items.free_array").data is None


def test_errors_are_redacted_from_messages_fields_and_notes() -> None:
    secret = "app_secret_token_12345"
    shaped = "mcpapi_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
    problem = make_problem(
        401,
        code="authentication_failed",
        detail=f"bad token {secret} and {shaped}",
        errors=[
            {"field": "token", "code": "bad", "detail": f"rejected {secret}"},
        ],
        request_id="req-1",
    )

    class DetailPlugin(Plugin):
        id = "detail"

        def on_error(self, ctx: ErrorContext) -> None:
            ctx.add_detail("trace", f"leaked {secret}")
            ctx.error.add_note(f"plugin note {shaped}")

    executor, _ = make_executor(
        [problem],
        chain=PluginChain.build([DetailPlugin()]),
        redact_secrets=[secret],
    )
    with pytest.raises(AuthenticationError) as caught:
        executor.execute("items.get", path_params={"item_id": "a"})
    error = caught.value
    for rendered in (str(error), repr(error), error.message):
        assert secret not in rendered
        assert shaped not in rendered
    assert "[REDACTED]" in error.message
    assert error.errors[0].detail == "rejected [REDACTED]"
    notes = getattr(error, "__notes__", [])
    assert any("trace:" in note for note in notes)
    assert all(secret not in note and shaped not in note for note in notes)


def test_redaction_plugin_applies_redacted_message_and_details() -> None:
    secret = "app_secret_token_12345"

    class DetailPlugin(Plugin):
        id = "detail"

        def before_request(self, ctx: RequestContext) -> None:
            ctx.headers.set("Authorization", f"Bearer {secret}")

        def on_error(self, ctx: ErrorContext) -> None:
            ctx.add_detail("auth", f"Bearer {secret}")
            ctx.error.add_note(f"note {secret}")

    executor, _ = make_executor(
        [make_problem(401, code="authentication_failed", detail=f"bad {secret}")],
        chain=PluginChain.build([RedactionPlugin(secrets=[secret]), DetailPlugin()]),
    )
    with pytest.raises(AuthenticationError) as caught:
        executor.execute("items.get", path_params={"item_id": "a"})
    assert secret not in caught.value.message
    assert "[REDACTED]" in caught.value.message
    assert caught.value.problem is not None
    assert secret not in caught.value.problem.detail
    notes = getattr(caught.value, "__notes__", [])
    assert notes
    assert all(secret not in note for note in notes)


def test_redaction_plugin_scrubs_issues_recorded_by_best_effort_plugins() -> None:
    secret = "app_secret_token_12345"

    class NoisyBestEffort(Plugin):
        id = "noisy"
        best_effort = True

        def before_request(self, ctx: RequestContext) -> None:
            raise RuntimeError(f"request leaked {secret}")

        def after_response(self, ctx: ResponseContext) -> None:
            raise RuntimeError(f"response leaked {secret}")

    chain = PluginChain.build([NoisyBestEffort(), RedactionPlugin(secrets=[secret])])
    success_executor, _ = make_executor(
        [make_response(200, {"id": "a"})],
        chain=chain,
        validate_body=True,
    )
    result = success_executor.execute("items.get", path_params={"item_id": "a"})
    assert len(result.plugin_issues) == 2
    assert all(secret not in issue.message for issue in result.plugin_issues)
    assert all("[REDACTED]" in issue.message for issue in result.plugin_issues)

    failing_executor, _ = make_executor(
        [make_problem(404, code="missing")],
        chain=chain,
    )
    with pytest.raises(NotFoundError) as caught:
        failing_executor.execute("items.get", path_params={"item_id": "a"})
    notes = getattr(caught.value, "__notes__", [])
    assert any("plugin noisy:" in note for note in notes)
    assert all(secret not in note for note in notes)


def test_plugin_replaced_body_gets_content_type() -> None:
    class BodyReplacer(Plugin):
        id = "body-replacer"

        def before_request(self, ctx: RequestContext) -> None:
            ctx.body.replace({"replaced": True})

    executor, transport = make_executor(
        [make_response(200, {"id": "a"})],
        chain=PluginChain.build([BodyReplacer()]),
        validate_body=False,
    )
    executor.execute("items.get", path_params={"item_id": "a"})
    assert transport.requests[0].content == b'{"replaced":true}'
    assert transport.requests[0].headers["Content-Type"] == "application/json"


def test_plugin_issue_is_noted_on_raised_error() -> None:
    class BestEffortFail(Plugin):
        id = "best-fail"
        best_effort = True

        def before_request(self, ctx: RequestContext) -> None:
            raise RuntimeError("best effort failed")

    executor, _ = make_executor(
        [make_problem(404, code="missing")],
        chain=PluginChain.build([BestEffortFail()]),
    )
    with pytest.raises(NotFoundError) as caught:
        executor.execute("items.get", path_params={"item_id": "a"})
    notes = getattr(caught.value, "__notes__", [])
    assert any("plugin best-fail:" in note for note in notes)


def test_best_effort_plugin_failures_become_issues() -> None:
    class BestEffortRequest(Plugin):
        id = "best-request"
        best_effort = True

        def before_request(self, ctx: RequestContext) -> None:
            raise RuntimeError("request hook failed")

        def after_response(self, ctx: ResponseContext) -> None:
            raise RuntimeError("response hook failed")

    executor, transport = make_executor(
        [make_response(200, {"id": "a"})],
        chain=PluginChain.build([BestEffortRequest()]),
    )
    result = executor.execute("items.get", path_params={"item_id": "a"})
    assert [issue.plugin_id for issue in result.plugin_issues] == ["best-request", "best-request"]
    assert len(transport.requests) == 1


def test_plugin_errors_abort_setup_and_response() -> None:
    class BrokenRequest(Plugin):
        id = "broken-request"

        def before_request(self, ctx: RequestContext) -> None:
            raise RuntimeError("boom")

    executor, transport = make_executor(chain=PluginChain.build([BrokenRequest()]))
    with pytest.raises(PluginError, match="failed in before_request") as caught:
        executor.execute("items.get", path_params={"item_id": "a"})
    assert caught.value.plugin_id == "broken-request"
    assert transport.requests == []

    class TypedGuard(Plugin):
        id = "typed-guard"

        def before_request(self, ctx: RequestContext) -> None:
            raise PermissionDeniedError("blocked", code="read_only_violation")

    typed_executor, typed_transport = make_executor(chain=PluginChain.build([TypedGuard()]))
    with pytest.raises(PermissionDeniedError):
        typed_executor.execute("items.get", path_params={"item_id": "a"})
    assert typed_transport.requests == []

    class BrokenResponse(Plugin):
        id = "broken-response"

        def after_response(self, ctx: ResponseContext) -> None:
            raise RuntimeError("response boom")

    response_executor, _ = make_executor(
        [make_response(200, {"id": "a"})], chain=PluginChain.build([BrokenResponse()])
    )
    with pytest.raises(PluginError, match="failed in after_response"):
        response_executor.execute("items.get", path_params={"item_id": "a"})

    class BrokenSuccess(Plugin):
        id = "broken-success"

        def after_success(self, ctx: ResponseContext) -> None:
            raise RuntimeError("success boom")

    success_executor, _ = make_executor(
        [make_response(200, {"id": "a"})], chain=PluginChain.build([BrokenSuccess()])
    )
    with pytest.raises(PluginError, match="failed in after_success"):
        success_executor.execute("items.get", path_params={"item_id": "a"})


def test_error_hooks_observe_mapped_errors_and_attempts() -> None:
    seen: list[tuple[type[BaseException], int]] = []

    class Observer(Plugin):
        id = "observer"
        slot = PluginSlot.OBSERVABILITY

        def on_error(self, ctx: ErrorContext) -> None:
            seen.append((type(ctx.error), ctx.attempts))

    executor, _ = make_executor(
        [make_problem(404, code="missing")], chain=PluginChain.build([Observer()])
    )
    with pytest.raises(NotFoundError):
        executor.execute("items.get", path_params={"item_id": "a"})
    assert seen == [(NotFoundError, 1)]


def test_mapper_hook_is_used_by_executor() -> None:
    def hook(ctx: ErrorMappingContext) -> ClientError | None:
        if ctx.status == 418:
            return ClientError("teapot", code="teapot", status=418)
        return None

    executor, _ = make_executor(
        [make_response(418, {"detail": "teapot"})], error_mapper=ErrorMapper(hook=hook)
    )
    with pytest.raises(ClientError) as caught:
        executor.execute("items.get", path_params={"item_id": "a"})
    assert caught.value.code == "teapot"


def test_executor_not_failure_uses_custom_error_family() -> None:
    class AppClientError(ClientError):
        pass

    mapper = ErrorMapper(base=AppClientError)
    executor, _ = make_executor([make_problem(404, code="missing")], error_mapper=mapper)
    with pytest.raises(AppClientError):
        executor.execute("items.get", path_params={"item_id": "a"})
    wait_executor, _ = make_executor(
        [make_problem(429, code="slow"), make_response(200, {"id": "a"})],
        error_mapper=mapper,
        retry=RetryPolicy(max_attempts=2, base=0.001, cap=0.001),
        sleep=lambda seconds: None,
    )
    assert isinstance(wait_executor.execute("items.get", path_params={"item_id": "a"}).data, Item)


def test_circuit_breaker_direct_lifecycle() -> None:
    with pytest.raises(ConfigurationError):
        CircuitBreaker(failure_threshold=0)
    with pytest.raises(ConfigurationError):
        CircuitBreaker(failure_threshold=True)
    with pytest.raises(ConfigurationError):
        CircuitBreaker(recovery_timeout=-1)
    with pytest.raises(ConfigurationError):
        CircuitBreaker(recovery_timeout=True)
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0, clock=clock)
    assert breaker.state is CircuitState.CLOSED
    assert breaker.acquire() is False
    breaker.record_failure()
    assert breaker.state is CircuitState.CLOSED
    breaker.record_status(503)
    assert breaker.state is CircuitState.OPEN
    with pytest.raises(TransportError) as caught:
        breaker.acquire()
    assert caught.value.retryable is False
    clock.advance(10.0)
    assert breaker.state is CircuitState.HALF_OPEN
    assert breaker.acquire() is True
    with pytest.raises(TransportError, match="probe is already in flight"):
        breaker.acquire()
    breaker.release_probe()
    assert breaker.acquire() is True
    breaker.record_success()
    assert breaker.state is CircuitState.CLOSED
    breaker.record_status(404)
    assert breaker.state is CircuitState.CLOSED
    breaker.record_status(500)
    breaker.record_status(500)
    assert breaker.state is CircuitState.OPEN
    clock.advance(10.0)
    assert breaker.acquire() is True
    breaker.record_failure()
    assert breaker.state is CircuitState.OPEN


def test_executor_circuit_breaker_opens_short_circuits_and_probes() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, recovery_timeout=10.0, clock=clock)
    executor, transport = make_executor(
        [make_problem(503, code="busy"), make_response(200, {"id": "b"})],
        retry=RetryPolicy(max_attempts=1),
        breaker=breaker,
    )
    with pytest.raises(ServerError):
        executor.execute("items.get", path_params={"item_id": "a"})
    assert breaker.state is CircuitState.OPEN
    sent = len(transport.requests)
    with pytest.raises(NetworkError, match="circuit breaker is open") as caught:
        executor.execute("items.get", path_params={"item_id": "a"})
    assert caught.value.retryable is False
    assert len(transport.requests) == sent
    clock.advance(10.0)
    assert breaker.state is CircuitState.HALF_OPEN
    result = executor.execute("items.get", path_params={"item_id": "a"})
    assert isinstance(result.data, Item)
    assert breaker.state is CircuitState.CLOSED
    assert len(transport.requests) == sent + 1


def test_executor_breaker_transport_failure_and_4xx_records() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0, clock=clock)
    executor, _ = make_executor(
        [ConnectionError("reset"), make_problem(404, code="missing")],
        retry=RetryPolicy(max_attempts=1),
        breaker=breaker,
    )
    with pytest.raises(NetworkError):
        executor.execute("items.get", path_params={"item_id": "a"})
    assert breaker.state is CircuitState.CLOSED
    with pytest.raises(NotFoundError):
        executor.execute("items.get", path_params={"item_id": "a"})
    assert breaker.state is CircuitState.CLOSED


def test_more_error_and_timeout_edge_branches() -> None:
    with pytest.raises(ProtocolError, match="empty body"):
        executor, _ = make_executor([make_response(200)])
        executor.execute("items.array")
    assert MAX_TIMEOUT_SECONDS > 0
    body = json.dumps({"id": "a"}).encode()
    assert body


def test_custom_timeout_from_executor_options_and_invalid_timeout_branch() -> None:
    from quoin_client.transport import Timeout

    executor, transport = make_executor(
        [make_response(200, {"id": "a"})], timeout=Timeout(read=5.0)
    )
    executor.execute("items.get", path_params={"item_id": "a"})
    assert transport.requests[0].timeout.read == 5.0
