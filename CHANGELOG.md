# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2027-01-02

### Added

- `HttpxSyncTransport` and `HttpxAsyncTransport` accept an optional `ca_bundle`
  path (`str` or `os.PathLike`) to configure an explicit PEM trust anchor with
  `ssl.create_default_context(cafile=...)` (`CERT_REQUIRED`, hostname checking
  enabled). TLS verification remains on, redirects remain off, `trust_env=False`
  remains enforced, and proxy/SSL environment variables remain ignored. Missing,
  non-file, or invalid bundle paths raise `ConfigurationError`.

## [0.1.0] - 2026-12-30

### Added

- Transport layer: bounded `Timeout`, `PreparedRequest`, `RawResponse`,
  `HttpxSyncTransport`/`HttpxAsyncTransport` with redirects off, TLS
  verification on, no cookie replay, bounded streaming responses, injectable
  transport protocols, generic API base-URL normalization and redacting
  representations.
- Retry policy: safe-method and `retry_safe` rules, transient status set
  (`429`, `502`, `503`, `504`), bounded full-jitter backoff, `Retry-After`
  parsing/cap (delta-seconds and HTTP-date) and injectable clock, sleeper and
  random source.
- Operation registry and sync/async executors: operation metadata validation,
  path/query/header/body rendering, optional strict query/body validation,
  plugin pipeline, per-operation retry overrides and response parsing for
  models, arrays, pages and no-content responses.
- Errors and problems: configurable `ClientError` base with thin dynamic error
  families, RFC 9457 `Problem`/`FieldError` parsing, status/network/timeout
  errors, per-client mapper hooks and secret/header redaction.
- Plugins: generic plugin base, typed contexts, ordered plugin chain and
  built-in auth, correlation, redaction, URL-guard and idempotency plugins.
- Pagination: offset, page-number and cursor iteration with caps, probe/cap
  handling, configurable envelope keys and sync/async parity.
- Testing helpers: deterministic fake sync/async transports, recorded
  transports, response/problem builders, fake clock and recording sleepers.

### Changed

- Httpx transports now construct clients with `trust_env=False`, so proxy and
  TLS environment variables cannot alter requests; `api_prefix` validation
  rejects queries, fragments, whitespace/control characters, `//` prefixes and
  dot segments.
- `UrlGuardPlugin` rejects non-public addresses (including multicast,
  link-local, private, reserved, loopback, unspecified and IPv4-mapped IPv6
  forms), caches resolved hostnames for `cache_ttl` seconds, and supports async
  request validation with an optional `async_resolver` or `asyncio.to_thread`
  offload from async executors. Supplying `async_resolver` defers DNS
  resolution from construction to request time (static prechecks still run).
- Plugins that override only `before_request_async` now require
  `AsyncExecutor`; `SyncExecutor` rejects them with `ConfigurationError`
  instead of silently skipping the hook.
- Executor failure finalization merges `RedactionPlugin` secrets with
  `redact_secrets`, redacts after every `on_error` hook, and scrubs recorded
  best-effort plugin issues; `redact_error` covers all error/problem text
  fields including blockers, code, type, instance and request id.
- `204`/`205` responses are accepted only for `ResponseKind.NO_CONTENT` or
  operations without a response model; a declared response model now raises
  `ProtocolError`.
- `retry_safe` on `POST`/`PATCH` is rejected by registry validation (policy
  remains safe methods plus `retry_safe` `PUT`/`DELETE`); transport retries
  honor `TransportError.retryable`.
- Retry backoff computes the exponential ceiling with bounded arithmetic so
  very large attempt numbers cannot overflow.
- Operation registry normalizes valid string enum values and rejects malformed
  enum values consistently for scope, response kind, idempotency, replay and
  pagination.
