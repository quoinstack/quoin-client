"""Plugin base/chain invariants, contexts and optional built-in plugins."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, SecretStr

from quoin_client.errors import (
    ClientError,
    ConfigurationError,
    NotFoundError,
    PermissionDeniedError,
    PluginError,
)
from quoin_client.plugins.base import (
    BodyMutator,
    ErrorContext,
    HeadersMutator,
    Plugin,
    PluginChain,
    PluginIssue,
    PluginSlot,
    QueryMutator,
    RequestContext,
    ResponseContext,
)
from quoin_client.plugins.builtin import (
    REDACTED,
    AuthPlugin,
    CorrelationPlugin,
    IdempotencyPlugin,
    RedactionPlugin,
    UrlGuardPlugin,
    is_valid_traceparent,
)
from quoin_client.registry import IdempotencySupport, Operation, Scope

BASE = "https://api.example/api/v1"


class Item(BaseModel):
    id: str


def make_operation(**overrides: object) -> Operation:
    values: dict[str, object] = {
        "id": "items.get",
        "method": "GET",
        "path": "/items",
        "resource": "items",
        "required_scope": Scope.READ,
        "request_model": None,
        "response_model": Item,
    }
    values.update(overrides)
    return Operation(**values)  # type: ignore[arg-type]


def context(
    *,
    method: str = "GET",
    path: str = "/items",
    headers: dict[str, str] | None = None,
    query: dict[str, object] | None = None,
    request_id: str | None = None,
    idempotency_key: str | None = None,
    idempotency: IdempotencySupport = IdempotencySupport.NONE,
) -> RequestContext:
    return RequestContext(
        operation=make_operation(method=method, idempotency=idempotency),
        base_url=BASE,
        path=path,
        headers=headers,
        query=query,  # type: ignore[arg-type]
        request_id=request_id,
        idempotency_key=idempotency_key,
    )


def response_context(**overrides: object) -> ResponseContext:
    values: dict[str, object] = {
        "operation": make_operation(),
        "status": 200,
        "headers": {"x-request-id": "req-1"},
        "request_id": "req-1",
        "attempts": 1,
        "duration_ms": 1.0,
        "data": None,
        "issues": [],
    }
    values.update(overrides)
    return ResponseContext(**values)  # type: ignore[arg-type]


def error_context(
    error: ClientError | None = None, issues: list[PluginIssue] | None = None
) -> ErrorContext:
    return ErrorContext(
        operation=make_operation(),
        error=error or NotFoundError("missing"),
        request_id="req-1",
        attempts=1,
        duration_ms=1.0,
        issues=[] if issues is None else issues,
    )


# -- contexts and mutators ---------------------------------------------------


def test_headers_mutator_validates_and_replaces_case_insensitively() -> None:
    headers = HeadersMutator({"Accept": "application/json"})
    headers.set("accept", "text/plain")
    assert headers.get("ACCEPT") == "text/plain"
    assert headers.get("accept") == "text/plain"
    assert headers.get("missing", "fallback") == "fallback"
    assert headers.items() == (("Accept", "text/plain"),)
    assert headers.as_dict() == {"Accept": "text/plain"}
    with pytest.raises(ConfigurationError):
        headers.set("bad header", "x")
    with pytest.raises(ConfigurationError):
        headers.set("X-Test", "bad\nvalue")
    with pytest.raises(ConfigurationError):
        HeadersMutator({"bad header": "x"})


def test_query_mutator_encodes_and_validates() -> None:
    query = QueryMutator({"a": "1", "skip": None, "flag": True, "no": False, "items": [1, "x"]})
    assert query.get("a") == "1"
    assert query.get("missing", "fallback") == "fallback"
    assert query.items()[0] == ("a", "1")
    assert "a=1" in query.encoded()
    assert "skip" not in query.encoded()
    assert "flag=true" in query.encoded()
    assert "no=false" in query.encoded()
    assert "items=1&items=x" in query.encoded()
    assert QueryMutator().encoded() == ""
    query.set("b", 2)
    assert query.get("b") == 2
    with pytest.raises(ConfigurationError):
        query.set("", 1)


def test_body_mutator_and_request_context() -> None:
    body = BodyMutator(None)
    assert body.get() is None
    body.replace({"a": 1})
    assert body.get() == {"a": 1}
    ctx = RequestContext(
        operation=make_operation(),
        base_url=BASE,
        path="/items",
        headers={"X-Test": "1"},
        query={"page": 2},
        body={"a": 1},
    )
    assert ctx.operation.id == "items.get"
    assert ctx.method == "GET"
    assert ctx.path == "/items"
    assert ctx.base_url == BASE
    assert ctx.url == f"{BASE}/items?page=2"
    assert ctx.body.get() == {"a": 1}
    assert ctx.idempotency_key is None
    assert ctx.request_id is None
    assert ctx.plugin_issues == ()
    ctx._record_issue(PluginIssue("p", "msg"))
    assert ctx.plugin_issues == (PluginIssue("p", "msg"),)


def test_response_context_properties_and_errors() -> None:
    ctx = response_context()
    assert ctx.operation.id == "items.get"
    assert ctx.status == 200
    assert ctx.headers == {"x-request-id": "req-1"}
    headers = ctx.headers
    headers["mutated"] = "no"
    assert "mutated" not in ctx.headers
    assert ctx.request_id == "req-1"
    assert ctx.attempts == 1
    assert ctx.duration_ms == 1.0
    assert ctx.data is None
    assert ctx.plugin_issues == ()
    assert ctx._success_deferred is False
    ctx._record_issue(PluginIssue("p", "m"))
    assert ctx.plugin_issues == (PluginIssue("p", "m"),)

    err_ctx = error_context()
    assert err_ctx.operation.id == "items.get"
    assert err_ctx.error.message == "missing"
    assert err_ctx.request_id == "req-1"
    assert err_ctx.attempts == 1
    assert err_ctx.duration_ms == 1.0
    assert err_ctx.details == {}
    err_ctx.add_detail("k", "v")
    assert err_ctx.details == {"k": "v"}
    details = dict(err_ctx.details)
    details["x"] = "y"
    assert err_ctx.details == {"k": "v"}
    assert err_ctx.redacted_message is None
    err_ctx.set_redacted_message("safe")
    assert err_ctx.redacted_message == "safe"
    err_ctx._record_issue(PluginIssue("p", "m"))
    assert err_ctx.plugin_issues == (PluginIssue("p", "m"),)
    with pytest.raises(ValueError):
        err_ctx.add_detail("", "v")
    with pytest.raises(ValueError):
        err_ctx.set_redacted_message("")


# -- built-in plugins --------------------------------------------------------


def test_auth_plugin_injects_bearer_and_never_reveals_it() -> None:
    token = SecretStr("app_super_secret")
    plugin = AuthPlugin(token)
    ctx = context()
    plugin.before_request(ctx)
    assert ctx.headers.get("Authorization") == "Bearer app_super_secret"
    assert plugin.token_configured is True
    assert "app_super_secret" not in repr(plugin)
    assert AuthPlugin(SecretStr("")).token_configured is False
    with pytest.raises(ConfigurationError):
        AuthPlugin("plain")  # type: ignore[arg-type]


def test_correlation_plugin_sets_once_and_propagates_valid_traceparent() -> None:
    traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    plugin = CorrelationPlugin(generator=lambda: "generated")
    ctx = context()
    plugin.before_request(ctx)
    assert ctx.headers.get("X-Request-ID") == "generated"
    existing = context(headers={"X-Request-ID": "caller"})
    CorrelationPlugin(generator=lambda: "other").before_request(existing)
    assert existing.headers.get("X-Request-ID") == "caller"
    explicit = RequestContext(
        operation=make_operation(),
        base_url=BASE,
        path="/items",
        request_id="explicit",
        headers={"traceparent": traceparent},
    )
    CorrelationPlugin(generator=lambda: "generated").before_request(explicit)
    assert explicit.headers.get("X-Request-ID") == "explicit"
    assert explicit.headers.get("traceparent") == traceparent
    configured = RequestContext(operation=make_operation(), base_url=BASE, path="/items")
    CorrelationPlugin(traceparent=traceparent, generator=lambda: "g").before_request(configured)
    assert configured.headers.get("traceparent") == traceparent
    invalid = RequestContext(
        operation=make_operation(),
        base_url=BASE,
        path="/items",
        headers={"traceparent": "bad"},
    )
    CorrelationPlugin(traceparent="bad", generator=lambda: "g").before_request(invalid)
    assert invalid.headers.get("traceparent") == "bad"


def test_traceparent_validation() -> None:
    valid = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    assert is_valid_traceparent(valid) is True
    assert is_valid_traceparent(123) is False  # type: ignore[arg-type]
    assert is_valid_traceparent("ff-" + valid[3:]) is False
    assert is_valid_traceparent("00-" + "0" * 32 + "-00f067aa0ba902b7-01") is False
    assert is_valid_traceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-" + "0" * 16 + "-01") is False
    assert is_valid_traceparent("bad") is False


def test_redaction_plugin_scrubs_details_and_sets_safe_message() -> None:
    plugin = RedactionPlugin(secrets=[SecretStr("top-secret")])
    assert (
        plugin.redact("see top-secret and Bearer abc.def")
        == f"see {REDACTED} and Bearer {REDACTED}"
    )
    ctx = error_context(NotFoundError("missing top-secret"))
    ctx.add_detail("debug", "value top-secret")
    plugin.on_error(ctx)
    assert ctx.redacted_message is not None
    assert "top-secret" not in ctx.redacted_message
    assert ctx.details["debug"] == f"value {REDACTED}"
    assert ctx.details["error_message"] == ctx.redacted_message
    merged = plugin.merged_with(RedactionPlugin(secrets=["other"]))
    assert merged.redact("top-secret other") == f"{REDACTED} {REDACTED}"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://api.example.com/api/v1/items", "https://api.example.com/api/v1/items"),
        ("https://api.example.com:443/x", "https://api.example.com:443/x"),
    ],
)
def test_url_guard_accepts_same_origin_public_host(url: str, expected: str) -> None:
    guard = UrlGuardPlugin(
        "https://api.example.com/api/v1", resolver=lambda host: ("93.184.216.34",)
    )
    guard.validate_url(url)
    assert "api.example.com" in repr(guard)
    assert "token" not in repr(guard).lower()
    assert expected


def test_url_guard_rejects_origin_userinfo_and_non_http() -> None:
    guard = UrlGuardPlugin("https://api.example.com", resolver=lambda host: ("93.184.216.34",))
    with pytest.raises(ConfigurationError, match="leaves the configured origin"):
        guard.validate_url("https://evil.example.com/x")
    with pytest.raises(ConfigurationError, match="userinfo"):
        guard.validate_url("https://user:pass@api.example.com/x")
    with pytest.raises(ConfigurationError, match="absolute http"):
        guard.validate_url("ftp://api.example.com/x")
    with pytest.raises(ConfigurationError, match="no host"):
        guard.validate_url("https:///x")
    with pytest.raises(ConfigurationError, match="port"):
        UrlGuardPlugin("https://api.example.com:99999")
    with pytest.raises(ConfigurationError, match="userinfo"):
        UrlGuardPlugin("https://user:pass@api.example.com")
    with pytest.raises(ConfigurationError, match="absolute http"):
        UrlGuardPlugin("ftp://api.example.com")


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "169.254.169.254",
        "192.168.1.10",
        "0.0.0.0",
        "::1",
        "fd00::1",
        "224.0.0.1",
        "224.0.0.251",
        "239.255.255.250",
        "ff02::1",
        "ff05::1:3",
        "fe80::1",
        "240.0.0.1",
        "255.255.255.255",
        "::ffff:224.0.0.1",
        "::ffff:169.254.169.254",
        "::ffff:10.0.0.5",
    ],
)
def test_url_guard_blocks_literal_non_public_addresses(address: str) -> None:
    url = f"https://[{address}]" if ":" in address else f"https://{address}"
    with pytest.raises(ConfigurationError, match="non-public"):
        UrlGuardPlugin(url, resolver=lambda host: ())


@pytest.mark.parametrize("address", ["224.0.0.1", "ff02::1", "::ffff:224.0.0.1"])
def test_url_guard_blocks_resolved_multicast_addresses(address: str) -> None:
    with pytest.raises(ConfigurationError, match="non-public"):
        UrlGuardPlugin("https://api.example.com", resolver=lambda host: (address,))


@pytest.mark.parametrize("host", ["localhost", "metadata.google.internal", "app.localhost"])
def test_url_guard_blocks_local_hostnames(host: str) -> None:
    with pytest.raises(ConfigurationError, match="local hostname"):
        UrlGuardPlugin(f"https://{host}", resolver=lambda name: ("93.184.216.34",))


@pytest.mark.parametrize("host", ["2130706433", "0x7f.1", "0177.0.0.1"])
def test_url_guard_blocks_non_canonical_numeric_hosts(host: str) -> None:
    with pytest.raises(ConfigurationError, match="non-canonical"):
        UrlGuardPlugin(f"https://{host}", resolver=lambda name: ("93.184.216.34",))


def test_url_guard_fails_closed_on_resolution_problems() -> None:
    with pytest.raises(ConfigurationError, match="could not resolve"):
        UrlGuardPlugin("https://api.example.com", resolver=lambda host: ())
    with pytest.raises(ConfigurationError, match="could not resolve"):
        UrlGuardPlugin(
            "https://api.example.com",
            resolver=lambda host: (_ for _ in ()).throw(OSError("dns down")),
        )
    with pytest.raises(ConfigurationError, match="invalid address"):
        UrlGuardPlugin("https://api.example.com", resolver=lambda host: ("not-an-ip",))
    with pytest.raises(ConfigurationError, match="non-public"):
        UrlGuardPlugin("https://api.example.com", resolver=lambda host: ("10.0.0.5",))
    with pytest.raises(ConfigurationError, match="custom"):
        UrlGuardPlugin(
            "https://api.example.com",
            resolver=lambda host: (_ for _ in ()).throw(ConfigurationError("custom")),
        )
    with pytest.raises(ConfigurationError, match="empty hostname"):
        UrlGuardPlugin("https://./x", resolver=lambda host: ())


def test_url_guard_mapped_ipv6_and_allow_private() -> None:
    with pytest.raises(ConfigurationError, match="non-public"):
        UrlGuardPlugin("https://api.example.com", resolver=lambda host: ("::ffff:10.0.0.5",))
    guard = UrlGuardPlugin(
        "https://api.example.com",
        allow_private_network=True,
        resolver=lambda host: ("10.0.0.5",),
    )
    guard.validate_url("https://api.example.com/x")
    assert "allow_private_network=True" in repr(guard)
    public_literal = UrlGuardPlugin("https://93.184.216.34/api/v1")
    public_literal.before_request(
        RequestContext(
            operation=make_operation(),
            base_url="https://93.184.216.34/api/v1",
            path="/items",
        )
    )
    assert "93.184.216.34" in repr(public_literal)


def test_url_guard_default_resolver_uses_socket_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    def fake_getaddrinfo(host: str, port: object, **kwargs: object) -> list[tuple[object, ...]]:
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0)),
            (
                socket.AF_INET6,
                socket.SOCK_STREAM,
                6,
                "",
                ("2606:2800:220:1:248:1893:25c8:1946", 0),
            ),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    guard = UrlGuardPlugin("https://api.example.com")
    guard.validate_url("https://api.example.com/x")


@pytest.mark.parametrize("cache_ttl", [-1, float("inf"), float("nan"), True, "10"])
def test_url_guard_rejects_invalid_cache_ttl(cache_ttl: object) -> None:
    with pytest.raises(ConfigurationError, match="cache_ttl"):
        UrlGuardPlugin(
            "https://api.example.com",
            resolver=lambda host: ("93.184.216.34",),
            cache_ttl=cache_ttl,  # type: ignore[arg-type]
        )


def test_url_guard_caches_resolved_hostnames_until_ttl_expires() -> None:
    from quoin_client.testing import FakeClock

    clock = FakeClock()
    calls: list[str] = []

    def resolver(host: str) -> tuple[str, ...]:
        calls.append(host)
        return ("93.184.216.34",)

    guard = UrlGuardPlugin(
        "https://api.example.com",
        resolver=resolver,
        cache_ttl=10.0,
        clock=clock,
    )
    assert calls == ["api.example.com"]  # constructor validation
    guard.validate_url("https://api.example.com/x")
    guard.validate_url("https://api.example.com/y")
    assert calls == ["api.example.com", "api.example.com"]
    clock.advance(11.0)
    guard.validate_url("https://api.example.com/z")
    assert calls == ["api.example.com", "api.example.com", "api.example.com"]
    guard.validate_url("https://api.example.com/again")
    assert calls == ["api.example.com", "api.example.com", "api.example.com"]
    guard.clear_cache()
    guard.validate_url("https://api.example.com/after-clear")
    assert calls == [
        "api.example.com",
        "api.example.com",
        "api.example.com",
        "api.example.com",
    ]

    uncached: list[str] = []

    def uncached_resolver(host: str) -> tuple[str, ...]:
        uncached.append(host)
        return ("93.184.216.34",)

    no_cache = UrlGuardPlugin(
        "https://api.example.com",
        resolver=uncached_resolver,
        cache_ttl=0,
        clock=clock,
    )
    no_cache.validate_url("https://api.example.com/x")
    no_cache.validate_url("https://api.example.com/y")
    assert uncached == ["api.example.com", "api.example.com", "api.example.com"]


async def test_url_guard_async_resolver_and_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from quoin_client.testing import FakeClock

    clock = FakeClock()
    calls: list[str] = []
    sync_calls: list[str] = []

    def sync_resolver(host: str) -> tuple[str, ...]:
        sync_calls.append(host)
        return ("93.184.216.34",)

    async def async_resolver(host: str) -> tuple[str, ...]:
        calls.append(host)
        return ("93.184.216.34",)

    guard = UrlGuardPlugin(
        "https://api.example.com",
        resolver=sync_resolver,
        async_resolver=async_resolver,
        cache_ttl=60.0,
        clock=clock,
    )
    assert calls == []
    assert sync_calls == []
    await guard.validate_url_async("https://api.example.com/x")
    await guard.validate_url_async("https://api.example.com/y")
    assert calls == ["api.example.com"]
    assert sync_calls == []
    clock.advance(61.0)
    await guard.validate_url_async("https://api.example.com/z")
    assert calls == ["api.example.com", "api.example.com"]
    assert sync_calls == []

    async def failing_resolver(host: str) -> tuple[str, ...]:
        raise OSError("dns down")

    with pytest.raises(ConfigurationError, match="could not resolve"):
        await UrlGuardPlugin(
            "https://api.example.com",
            async_resolver=failing_resolver,
        ).validate_url_async("https://api.example.com/x")

    offloaded: list[object] = []
    real_to_thread = asyncio.to_thread

    async def fake_to_thread(func: object, *args: object, **kwargs: object) -> object:
        offloaded.append(func)
        return await real_to_thread(func, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("quoin_client.plugins.builtin.url_guard.asyncio.to_thread", fake_to_thread)
    guard_thread = UrlGuardPlugin(
        "https://api.example.com",
        resolver=lambda host: ("93.184.216.34",),
        cache_ttl=0,
    )
    await guard_thread.validate_url_async("https://api.example.com/x")
    assert offloaded


def test_url_guard_both_resolvers_defer_sync_constructor_call() -> None:
    sync_calls: list[str] = []

    def sync_resolver(host: str) -> tuple[str, ...]:
        sync_calls.append(host)
        return ("93.184.216.34",)

    async def async_resolver(host: str) -> tuple[str, ...]:
        raise AssertionError("async resolver should not be called for sync validation")

    guard = UrlGuardPlugin(
        "https://api.example.com",
        resolver=sync_resolver,
        async_resolver=async_resolver,
        cache_ttl=0,
    )
    assert sync_calls == []
    guard.validate_url("https://api.example.com/x")
    assert sync_calls == ["api.example.com"]


def test_idempotency_plugin_rules() -> None:
    optional = context(idempotency=IdempotencySupport.OPTIONAL, idempotency_key="key-1")
    IdempotencyPlugin().before_request(optional)
    assert optional.headers.get("Idempotency-Key") == "key-1"
    none_ctx = context(idempotency=IdempotencySupport.NONE, idempotency_key="key-1")
    with pytest.raises(ConfigurationError, match="does not accept"):
        IdempotencyPlugin().before_request(none_ctx)
    invalid = context(idempotency=IdempotencySupport.OPTIONAL, idempotency_key="")
    with pytest.raises(ConfigurationError, match="1-255"):
        IdempotencyPlugin().before_request(invalid)
    required_missing = context(idempotency=IdempotencySupport.REQUIRED)
    with pytest.raises(ConfigurationError, match="requires an Idempotency-Key"):
        IdempotencyPlugin().before_request(required_missing)
    required_present = context(idempotency=IdempotencySupport.REQUIRED, idempotency_key="key-2")
    IdempotencyPlugin().before_request(required_present)
    assert required_present.headers.get("Idempotency-Key") == "key-2"
    non_string = context(idempotency=IdempotencySupport.OPTIONAL, idempotency_key=123)
    with pytest.raises(ConfigurationError, match="1-255"):
        IdempotencyPlugin().before_request(non_string)


# -- chain -------------------------------------------------------------------


class _OrderPlugin(Plugin):
    def __init__(
        self, plugin_id: str, slot: PluginSlot, calls: list[str], *, protected: bool = False
    ) -> None:
        self.id = plugin_id
        self.slot = slot
        self.protected = protected
        self._calls = calls

    def before_request(self, ctx: RequestContext) -> None:
        self._calls.append(f"request:{self.id}")

    def after_response(self, ctx: ResponseContext) -> None:
        self._calls.append(f"response:{self.id}")

    def after_success(self, ctx: ResponseContext) -> None:
        self._calls.append(f"success:{self.id}")

    def on_error(self, ctx: ErrorContext) -> None:
        self._calls.append(f"error:{self.id}")


def test_chain_orders_hooks_and_defers_security_in_requests() -> None:
    calls: list[str] = []
    chain = PluginChain.build(
        (
            _OrderPlugin("obs", PluginSlot.OBSERVABILITY, calls),
            _OrderPlugin("guard", PluginSlot.SECURITY, calls, protected=True),
            _OrderPlugin("policy", PluginSlot.IDEMPOTENCY, calls),
            _OrderPlugin("auth", PluginSlot.AUTH, calls, protected=True),
        )
    )
    assert chain.plugin_ids() == ("guard", "auth", "policy", "obs")
    assert len(chain.plugins) == 4
    chain.before_request(context())
    assert calls == [
        "request:auth",
        "request:policy",
        "request:obs",
        "request:guard",
    ]
    calls.clear()
    chain.after_response(response_context())
    assert calls == ["response:obs", "response:policy", "response:auth", "response:guard"]
    calls.clear()
    chain.after_success(response_context())
    assert calls == ["success:obs", "success:policy", "success:auth", "success:guard"]
    calls.clear()
    chain.on_error(error_context())
    assert calls == ["error:obs", "error:policy", "error:auth", "error:guard"]


def test_chain_rejects_invalid_configurations() -> None:
    plugin = _OrderPlugin("a", PluginSlot.OBSERVABILITY, [])
    with pytest.raises(ConfigurationError, match="duplicate plugin id"):
        PluginChain.build((plugin, plugin))
    with pytest.raises(ConfigurationError, match="non-empty id"):
        PluginChain.build((_OrderPlugin("", PluginSlot.OBSERVABILITY, []),))
    with pytest.raises(ConfigurationError, match="required plugin"):
        PluginChain.build((plugin,), required=frozenset({"auth"}))
    with pytest.raises(ConfigurationError, match="reserved AUTH slot"):
        PluginChain.build((_OrderPlugin("auth", PluginSlot.AUTH, []),))
    with pytest.raises(ConfigurationError, match="reserved SECURITY slot"):
        PluginChain.build((_OrderPlugin("guard", PluginSlot.SECURITY, []),))

    class ProtectedBestEffort(Plugin):
        id = "protected"
        protected = True
        best_effort = True

    with pytest.raises(ConfigurationError, match="cannot be best-effort"):
        PluginChain.build((ProtectedBestEffort(),))


def test_best_effort_plugin_failure_is_recorded() -> None:
    class Broken(Plugin):
        id = "broken"
        best_effort = True

        def before_request(self, ctx: RequestContext) -> None:
            raise RuntimeError("nope")

    chain = PluginChain.build((Broken(),))
    ctx = context()
    chain.before_request(ctx)
    assert [issue.plugin_id for issue in ctx.plugin_issues] == ["broken"]
    assert "RuntimeError: nope" in ctx.plugin_issues[0].message


def test_non_best_effort_plugin_failure_wraps_in_plugin_error() -> None:
    class Broken(Plugin):
        id = "broken"

        def before_request(self, ctx: RequestContext) -> None:
            raise RuntimeError("nope")

    with pytest.raises(PluginError, match="failed in before_request") as caught:
        PluginChain.build((Broken(),)).before_request(context())
    assert caught.value.plugin_id == "broken"


class _AsyncOnlyPlugin(Plugin):
    id = "async-only"

    async def before_request_async(self, ctx: RequestContext) -> None:
        ctx.headers.set("X-Async-Only", "1")


def test_async_only_plugin_is_rejected_by_sync_chain() -> None:
    chain = PluginChain.build([_AsyncOnlyPlugin()])
    with pytest.raises(ConfigurationError, match="before_request_async"):
        chain.before_request(context())


async def test_async_only_plugin_runs_through_async_chain() -> None:
    ctx = context()
    await PluginChain.build([_AsyncOnlyPlugin()]).before_request_async(ctx)
    assert ctx.headers.get("X-Async-Only") == "1"


def test_typed_plugin_errors_propagate_unchanged() -> None:
    class Guarded(Plugin):
        id = "guarded"

        def before_request(self, ctx: RequestContext) -> None:
            raise PermissionDeniedError("blocked", code="read_only_violation")

    with pytest.raises(PermissionDeniedError) as caught:
        PluginChain.build((Guarded(),)).before_request(context())
    assert caught.value.code == "read_only_violation"


@pytest.mark.parametrize(
    "replacement",
    [PermissionDeniedError("replacement"), RuntimeError("replacement")],
)
def test_on_error_never_replaces_the_original_error(replacement: Exception) -> None:
    class FailingOnError(Plugin):
        id = "failing_on_error"

        def on_error(self, ctx: ErrorContext) -> None:
            raise replacement

    original = NotFoundError("original failure")
    ctx = error_context(original)
    PluginChain.build((FailingOnError(),)).on_error(ctx)
    assert ctx.error is original
    notes = getattr(original, "__notes__", [])
    assert any("failed during on_error" in note for note in notes)
    assert all("replacement" not in note for note in notes)


def test_plugin_issue_is_frozen_value() -> None:
    issue = PluginIssue("p", "m")
    assert issue == PluginIssue("p", "m")
    assert issue != PluginIssue("q", "m")
    with pytest.raises(AttributeError):
        issue.message = "x"  # type: ignore[misc]
