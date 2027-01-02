# AGENTS.md

## Purpose

Quoin is the ecosystem's shared Python client runtime (distribution
`quoin-client`, import package `quoin_client`). It owns transport, retry,
operation execution, plugins, pagination, errors/problems and testing doubles;
each host application keeps its generated models, `operations.py`, resources,
error taxonomy and public client facade in its owning repository. This repo
stays standalone and never imports a host or sibling repo.

## Repository layout

- `src/quoin_client/` -- the typed import package (`py.typed`):
  - `transport.py` -- protocols, bounded httpx sync/async transports, timeout,
    base-URL normalization, redacting request/response reprs.
  - `retry.py` -- retry classification, backoff, `Retry-After` cap.
  - `registry.py` -- declarative `Operation`/`OperationRegistry` validation.
  - `executor.py` -- sync/async operation execution, plugin pipeline, retry
    loop, response parsing, optional circuit breaker.
  - `errors.py` -- configurable `ClientError`, RFC 9457 `Problem`/`FieldError`,
    `ErrorMapper`, error families and redaction.
  - `redaction.py` -- shared secret/header/text redactor.
  - `pagination.py` -- offset/page/cursor iteration helpers.
  - `testing.py` -- deterministic fake transports, builders, clock and sleepers.
  - `plugins/` -- `base.py` (protocol, contexts, ordered chain) and optional
    generic `builtin/` plugins.
- `tests/` -- pytest suite covering sync/async parity, determinism, redaction,
  error parsing/mapping, retries, plugins, pagination and packaging.
- `pyproject.toml` -- metadata, uv build backend, ruff/mypy/pytest/coverage
  config. `uv.lock` is committed and generated.
- `.github/workflows/ci.yml` -- reusable CI (also called by the publish gate).
- `.github/workflows/publish.yml` -- tag-gated Trusted Publishing to PyPI.

## Commands

- Lock: `uv lock` / `uv lock --check` (offline when needed: `uv lock --offline`)
- Install locked: `uv sync --frozen`
- Tests with branch coverage (floor 95%): `uv run pytest`
- Lint: `uv run ruff check .`
- Format check: `uv run ruff format --check .` (write: `uv run ruff format .`)
- Type check (strict): `uv run mypy`
- Build: `uv build --no-sources` (inspect `dist/` for forbidden files)
- Everything before a commit: `uv lock --check`, `uv sync --frozen`,
  `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`,
  `uv run pytest`, `uv build --no-sources`

## Conventions

- `requires-python >= 3.14`; runtime dependencies are only `httpx` and
  `pydantic` (matching the owning clients). Never import FastAPI, Starlette,
  SQLAlchemy or any host/server package.
- Keep generated clients and app-specific operations/models/error taxonomies
  host-local. Shared code must not branch on an operation id or app name.
- TLS verification is always on, redirects are always off and `trust_env=False`
  in the httpx transports; do not add a switch to disable verification,
  redirects, or environment isolation. An optional explicit `ca_bundle` path
  may configure a verified trust anchor, but proxy/SSL environment variables
  remain ignored. Cookies are never replayed.
- Response bodies are bounded by `max_response_bytes`; never read an unbounded
  body into memory.
- Secrets/tokens never appear in a repr, exception message, note or log line.
  Prepared requests and raw responses redact credential headers; executor
  errors are scrubbed with configured secrets and token patterns.
- Retry is owned solely by the executor. Safe methods may retry; `PUT`/`DELETE`
  only with `retry_safe` and a documented reason; `POST`/`PATCH` are rejected
  for `retry_safe` and never retried by default. Backoff, elapsed budget,
  attempts and `Retry-After` are bounded.
- `UrlGuardPlugin` rejects explicit non-public address classes, caches
  resolved public hostnames for `cache_ttl`, defers DNS resolution from
  construction when `async_resolver` is supplied, and uses an
  async/offloaded resolver path from async executors.
- Async-only plugins (overriding only `before_request_async`) require
  `AsyncExecutor`; `SyncExecutor` rejects them with `ConfigurationError`.
- Tests are behavioral and deterministic: no network and no real sleeps. Use
  `quoin_client.testing` fake transports, fake clock and recording sleepers.
  Every new branch gets a meaningful test, not just a coverage hit.
- `uv.lock` is generated: change dependency ranges in `pyproject.toml`, then
  re-lock; never hand-edit it. `.env` files and secrets are never committed.
- Cross-app behavior follows the ecosystem hub's `docs/principles.md`
  (ADR 0011): standalone first, integrate only at the edge over a public
  contract, and record the edge in the hub's `repos.yaml`.
- Distribution follows ADR 0012: public PyPI via Trusted Publishing only, tag
  `quoin-client-v<version>` gated on `pyproject.toml`, protected
  `pypi-quoin-client` environment, no long-lived tokens.
