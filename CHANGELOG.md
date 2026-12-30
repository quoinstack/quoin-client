# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
