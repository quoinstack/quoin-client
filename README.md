# quoin-client

Shared Python client runtime for the Quoin ecosystem: bounded httpx sync/async
transports, a deterministic retry policy, a generic operation registry and
executor, RFC 9457 problem/error mapping, plugin primitives, pagination
helpers and testing doubles. Each application keeps its own generated models,
operation table, typed resources, error taxonomy and public client facade in
its own repository; this package is only the exact-pinned shared runtime and
never imports an application.

## Status

Distributed as the `quoin-client` package; import it as `quoin_client`. See
[CHANGELOG.md](CHANGELOG.md) for release history and the PyPI project page for
published releases: <https://pypi.org/project/quoin-client/>. Releases are cut
from a `quoin-client-v<version>` tag and published by Trusted Publishing from
the protected `pypi-quoin-client` environment.

## Installation

Requires Python >= 3.14. Runtime dependencies match the owning clients:
`httpx>=0.28.1,<1` and `pydantic>=2.14.4,<3`. The distribution is typed
(`py.typed`).

```sh
uv add quoin-client
# or
pip install quoin-client
```

Host projects exact-pin the release they consume. To work from a checkout,
lock and install the development environment with `uv sync --frozen` (see
`AGENTS.md` for the authoritative command list).

## What is shared

- **Transport** (`quoin_client.transport`): `Timeout`, `PreparedRequest`,
  `RawResponse`, `SyncTransport`/`AsyncTransport` protocols,
  `HttpxSyncTransport`/`HttpxAsyncTransport` and `normalize_base_url`.
  Redirects are permanently off, TLS verification is permanently on,
  `trust_env=False` (proxy/TLS environment variables are ignored), cookies are
  never replayed and response reads are bounded by `max_response_bytes`.
  An optional `ca_bundle` path can supply an explicit PEM trust anchor while
  verification stays on and environment variables remain ignored. Reprs redact
  credential-bearing headers.
- **Retry** (`quoin_client.retry`): `RetryPolicy` with safe-method and
  `retry_safe` rules (only `PUT`/`DELETE`; `POST`/`PATCH` are rejected in
  validation), transient statuses (`429`, `502`, `503`, `504`), bounded
  full-jitter backoff, `Retry-After` parsing and cap, and injectable clock,
  sleeper and random source.
- **Registry and executor** (`quoin_client.registry`,
  `quoin_client.executor`): declarative `Operation` metadata with validation,
  and `SyncExecutor`/`AsyncExecutor` for path/query/header/body rendering,
  response parsing, problem mapping, retries, plugins and optional circuit
  breaking. `204`/`205` responses are accepted only for `NO_CONTENT` responses
  or operations without a response model. Concrete `operations.py`, models and
  resources stay host-local.
- **Errors** (`quoin_client.errors`): configurable `ClientError` base,
  `Problem`/`FieldError` parsing from RFC 9457 bodies, status/network/timeout
  error types, `ErrorMapper` hooks (custom base, status/code overrides,
  pre-mapping hook) and secret redaction across every error/problem text field
  and recorded plugin issue.
- **Plugins** (`quoin_client.plugins`): typed plugin contexts, ordered
  `PluginChain` (sync and async request hooks), best-effort issues and optional
  built-in auth, correlation, redaction, URL-guard and idempotency plugins.
  Plugins overriding only `before_request_async` run under `AsyncExecutor`;
  `SyncExecutor` rejects them with `ConfigurationError` rather than silently
  skipping the hook.
- **Pagination** (`quoin_client.pagination`): configurable offset, page-number
  and cursor iteration with envelope keys, total headers, probe rows, page
  size caps, hard row caps and sync/async parity.
- **Testing** (`quoin_client.testing`): deterministic fake sync/async
  transports, recorded transports, response/problem builders, fake clock and
  recording sleepers.

## Quick start

```python
from pydantic import BaseModel

from quoin_client import (
    Operation,
    OperationRegistry,
    RetryPolicy,
    Scope,
    SyncExecutor,
    normalize_base_url,
)
from quoin_client.testing import FakeClock, FakeSleeper, FakeTransport, make_response


class Item(BaseModel):
    id: str


registry = OperationRegistry(
    [
        Operation(
            id="items.get",
            method="GET",
            path="/items/{item_id}",
            resource="items",
            required_scope=Scope.READ,
            response_model=Item,
            path_params=("item_id",),
        )
    ]
)
transport = FakeTransport([make_response(200, {"id": "a"})])
clock = FakeClock()
executor = SyncExecutor(
    transport,
    registry=registry,
    base_url=normalize_base_url("https://api.example"),
    retry=RetryPolicy(max_attempts=2),
    clock=clock,
    sleep=FakeSleeper(clock),
)
result = executor.execute("items.get", path_params={"item_id": "a"})
assert isinstance(result.data, Item)
```

### Customizing the error base and mapping

An application keeps its public error names by subclassing `ClientError` (or
using the shared class directly) and passing an `ErrorMapper`:

```python
from quoin_client import (
    ClientError,
    ConflictError,
    ErrorMapper,
    NotFoundError,
    error_family,
)


class MyClientError(ClientError):
    default_code = "my_client_error"


class MyVersionConflictError(MyClientError, ConflictError):
    pass


family = error_family(MyClientError)
assert issubclass(family.not_found, NotFoundError)
assert issubclass(family.not_found, MyClientError)

mapper = ErrorMapper(
    base=MyClientError,
    code_overrides={(409, "version_conflict"): MyVersionConflictError},
)
error = mapper.from_response(
    status=409,
    content=b'{"code":"version_conflict","detail":"stale version"}',
)
assert isinstance(error, MyClientError)
assert isinstance(error, ConflictError)
```

Prefer a pre-mapping hook when the decision needs more than status/code:

```python
from quoin_client import ErrorMapper, ErrorMappingContext


def hook(ctx: ErrorMappingContext):
    if ctx.status == 418 and ctx.problem is not None:
        return MyClientError("teapot", code="teapot", status=ctx.status)
    return None


mapper = ErrorMapper(base=MyClientError, hook=hook)
```

### Security defaults

- `normalize_base_url` accepts absolute `https` URLs only; plain `http`
  requires `allow_insecure_http=True` and userinfo/query/fragment are rejected.
  `api_prefix` rejects `?`, `#`, whitespace/control characters, network-path
  `//...` prefixes and `.`/`..` dot segments; base URLs with `..` path segments
  are also rejected.
- The httpx transports always verify TLS, never follow redirects and construct
  clients with `trust_env=False`; there is no constructor switch to disable
  verification, redirects, or environment isolation. An optional `ca_bundle`
  path configures an explicit PEM trust anchor (verified context) without
  reading proxy/SSL environment variables. Cookies are cleared around every
  send.
- Response bodies are read with `DEFAULT_MAX_RESPONSE_BYTES` (bounded by
  `MAX_RESPONSE_BYTES`) and exceeding the bound raises
  `ResponseTooLargeError`.
- Prepared requests, raw responses and client errors redact credential headers
  and token-shaped values. The executor merges secrets from configured
  `redact_secrets` and `RedactionPlugin` instances and performs a final
  redaction pass after every `on_error` hook; recorded best-effort
  `PluginIssue.message` values are scrubbed too.
- Retries are limited to safe methods (and `PUT`/`DELETE` when an operation
  declares `retry_safe` with a reason; `POST`/`PATCH` cannot), transient
  statuses and retryable transport errors, with bounded attempts, elapsed time
  and `Retry-After` cap.
- `UrlGuardPlugin` rejects non-public addresses (loopback, link-local, private,
  reserved, multicast, unspecified and IPv4-mapped IPv6 forms), caches resolved
  public hostnames for `cache_ttl` seconds (default 300, `0` disables), and
  provides `before_request_async`/`validate_url_async` using an optional
  `async_resolver` or `asyncio.to_thread` for the sync resolver. When
  `async_resolver` is supplied, the constructor runs only static prechecks and
  defers DNS resolution to request time.

## Configuration

None from the environment: callers pass base URLs, timeouts, retry policies,
plugins, error mappers and secrets explicitly. There is no global mutable
client state, no default secret and no logging configuration.

## Layout

- `src/quoin_client/` -- the typed import package (`py.typed`):
  `transport`, `retry`, `registry`, `executor`, `errors`, `redaction`,
  `pagination`, `testing`.
- `src/quoin_client/plugins/` -- generic plugin base/chain/contexts plus
  optional built-ins.
- `tests/` -- behavioural tests covering transport, determinism, redaction,
  error parsing/mapping, retries, executor parity, plugins and pagination.
- `.github/workflows/` -- CI and the tag-gated Trusted Publishing workflow.

## Ecosystem integration

Optional and additive. Application clients exact-pin a published release and
keep their own models, operations, resources, error subclasses and client
facades. Nothing here imports a sibling repository.

## Verification

The checks CI runs (see `AGENTS.md` for authoritative commands):
`uv lock --check`, `uv sync --frozen`, `ruff check`, `ruff format --check`,
`mypy` (strict), `pytest` with branch coverage at or above 95%, and
`uv build --no-sources` plus wheel/sdist content inspection.

## Links

- Source, issues and releases: <https://github.com/quoinstack/quoin-client>
- PyPI: <https://pypi.org/project/quoin-client/>
- Changelog: [CHANGELOG.md](CHANGELOG.md)
- License: [LICENSE](LICENSE) (MIT)
