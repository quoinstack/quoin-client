"""Timeouts, base-URL normalization, bounded httpx transports and repr redaction."""

from __future__ import annotations

import asyncio
import ssl
from pathlib import Path

import httpx
import pytest

from quoin_client.errors import ConfigurationError, ResponseTooLargeError
from quoin_client.transport import (
    DEFAULT_MAX_RESPONSE_BYTES,
    MAX_RESPONSE_BYTES,
    MAX_TIMEOUT_SECONDS,
    HttpxAsyncTransport,
    HttpxSyncTransport,
    PreparedRequest,
    RawResponse,
    Timeout,
    normalize_base_url,
)


def test_timeout_defaults_are_bounded() -> None:
    timeout = Timeout()
    assert timeout.connect > 0
    assert timeout.read > 0
    assert timeout.write > 0
    assert timeout.pool > 0
    assert timeout.as_httpx().read == timeout.read


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "5"])
def test_timeout_rejects_invalid_values(value: object) -> None:
    with pytest.raises(ConfigurationError):
        Timeout(read=value)  # type: ignore[arg-type]


def test_timeout_rejects_values_over_the_ceiling() -> None:
    with pytest.raises(ConfigurationError):
        Timeout(read=MAX_TIMEOUT_SECONDS + 0.1)


def test_timeout_accepts_the_ceiling() -> None:
    assert Timeout(read=MAX_TIMEOUT_SECONDS).read == MAX_TIMEOUT_SECONDS


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://api.example", "https://api.example/api/v1"),
        ("https://api.example/", "https://api.example/api/v1"),
        ("https://api.example/api/v1", "https://api.example/api/v1"),
        ("https://api.example/api/v1/", "https://api.example/api/v1"),
        ("https://api.example/prefix", "https://api.example/prefix/api/v1"),
        ("https://api.example/prefix/api/v1", "https://api.example/prefix/api/v1"),
        ("https://api.example/api-gateway", "https://api.example/api-gateway/api/v1"),
        ("https://api.example/apis", "https://api.example/apis/api/v1"),
        (
            "https://api.example/api-gateway/api/v1",
            "https://api.example/api-gateway/api/v1",
        ),
    ],
)
def test_normalize_base_url_appends_the_api_prefix(url: str, expected: str) -> None:
    assert normalize_base_url(url) == expected


def test_normalize_base_url_custom_prefix_shapes() -> None:
    assert normalize_base_url("https://api.example", api_prefix="/api/v2") == (
        "https://api.example/api/v2"
    )
    assert normalize_base_url("https://api.example/v1", api_prefix="/v1") == (
        "https://api.example/v1"
    )
    assert normalize_base_url("https://api.example/base", api_prefix="/v1") == (
        "https://api.example/base/v1"
    )
    assert normalize_base_url("https://api.example", api_prefix="/v1") == ("https://api.example/v1")


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "api.example",
        "ftp://api.example",
        "https://user:pass@api.example",
        "https://api.example?x=1",
        "https://api.example#fragment",
        "https://api.example/api",
        "https://api.example/api/v2",
        "https://api.example/api/v1x",
        "https://api.example/api/v1/policies",
        "https://api.example/api/../api/v1",
        "  https://api.example  ",
        "https://api.example:99999",
    ],
)
def test_normalize_base_url_rejects_ambiguous_or_wrong_targets(url: str) -> None:
    with pytest.raises(ConfigurationError):
        normalize_base_url(url)


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        "/",
        "api/v1",
        "api/v1/",
        "//evil.example/api/v1",
        "/api/v1?x=1",
        "/api/v1#fragment",
        "/api/v1 ",
        "/api/v1\n",
        "/api/v1\t",
        "/api/v1\x7f",
        "/api/v1\x85",
        "/api/../v1",
        "/api/./v1",
    ],
)
def test_normalize_base_url_rejects_invalid_api_prefix(prefix: str) -> None:
    with pytest.raises(ConfigurationError):
        normalize_base_url("https://api.example", api_prefix=prefix)


def test_normalize_base_url_checks_hostname_and_plain_http() -> None:
    with pytest.raises(ConfigurationError):
        normalize_base_url("https:///api/v1")
    with pytest.raises(ConfigurationError):
        normalize_base_url("http://127.0.0.1:8000")
    assert (
        normalize_base_url("http://127.0.0.1:8000", allow_insecure_http=True)
        == "http://127.0.0.1:8000/api/v1"
    )


def _prepared(headers: dict[str, str] | None = None) -> PreparedRequest:
    return PreparedRequest(
        method="GET",
        url="https://api.example/api/v1/items",
        headers=headers or {"Accept": "application/json"},
        content=None,
        timeout=Timeout(),
    )


def test_prepared_request_repr_redacts_credentials() -> None:
    request = _prepared(
        {
            "Authorization": "Bearer secret-token",
            "Cookie": "session=secret",
            "Accept": "application/json",
        }
    )
    rendered = repr(request)
    assert "secret-token" not in rendered
    assert "session=secret" not in rendered
    assert "Bearer" not in rendered
    assert "REDACTED" in rendered
    assert "application/json" in rendered
    assert request.redacted_headers()["Authorization"] == "[REDACTED]"


def test_prepared_request_repr_reports_content_size() -> None:
    request = PreparedRequest(
        method="POST",
        url="https://api.example/api/v1/items",
        headers={},
        content=b"abc",
        timeout=Timeout(),
    )
    assert "content=<3 bytes>" in repr(request)


def test_raw_response_repr_redacts_credentials() -> None:
    response = RawResponse(
        status_code=200,
        headers={"set-cookie": "session=secret", "content-type": "application/json"},
        content=b"{}",
        request_id="req-1",
    )
    rendered = repr(response)
    assert "session=secret" not in rendered
    assert "REDACTED" in rendered
    assert "req-1" in rendered
    assert "content=<2 bytes>" in rendered


def test_httpx_sync_transport_sends_and_bounds() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            headers={"x-request-id": "req-1"},
            content=b'{"ok":true}',
        )

    transport = HttpxSyncTransport(httpx_transport=httpx.MockTransport(handler))
    try:
        response = transport.send(_prepared({"X-Request-ID": "req-1"}))
    finally:
        transport.close()
    assert response.status_code == 200
    assert response.request_id == "req-1"
    assert response.content == b'{"ok":true}'
    assert seen[0].headers["x-request-id"] == "req-1"
    assert seen[0].extensions["timeout"]["read"] == 30.0


async def test_httpx_async_transport_sends_and_bounds() -> None:
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, headers={"x-request-id": "req-2"}, content=b"{}")

    transport = HttpxAsyncTransport(httpx_async_transport=httpx.MockTransport(handler))
    try:
        response = await transport.send(_prepared({"X-Request-ID": "req-2"}))
    finally:
        await transport.aclose()
    assert response.status_code == 200
    assert response.request_id == "req-2"
    assert response.content == b"{}"
    assert seen[0].headers["x-request-id"] == "req-2"


def test_httpx_sync_transport_does_not_follow_redirects() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(302, headers={"location": "https://evil.example/"})

    transport = HttpxSyncTransport(httpx_transport=httpx.MockTransport(handler))
    try:
        response = transport.send(_prepared())
    finally:
        transport.close()
    assert response.status_code == 302
    assert calls == 1


async def test_httpx_async_transport_does_not_follow_redirects() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(302, headers={"location": "https://evil.example/"})

    transport = HttpxAsyncTransport(httpx_async_transport=httpx.MockTransport(handler))
    try:
        response = await transport.send(_prepared())
    finally:
        await transport.aclose()
    assert response.status_code == 302
    assert calls == 1


def test_httpx_constructors_force_tls_verification_and_no_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sync_kwargs: dict[str, object] = {}
    async_kwargs: dict[str, object] = {}
    real_client = httpx.Client
    real_async_client = httpx.AsyncClient

    def fake_client(**kwargs: object) -> httpx.Client:
        sync_kwargs.update(kwargs)
        return real_client(**kwargs)  # type: ignore[arg-type]

    def fake_async_client(**kwargs: object) -> httpx.AsyncClient:
        async_kwargs.update(kwargs)
        return real_async_client(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "Client", fake_client)
    monkeypatch.setattr(httpx, "AsyncClient", fake_async_client)
    sync_transport = HttpxSyncTransport()
    async_transport = HttpxAsyncTransport()
    sync_transport.close()
    assert sync_kwargs["verify"] is True
    assert sync_kwargs["follow_redirects"] is False
    assert sync_kwargs["trust_env"] is False
    assert async_kwargs["verify"] is True
    assert async_kwargs["follow_redirects"] is False
    assert async_kwargs["trust_env"] is False
    assert sync_transport._client._trust_env is False
    assert async_transport._client._trust_env is False
    asyncio.run(async_transport.aclose())


def test_env_proxy_and_ssl_triggers_do_not_alter_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("SSL_CERT_FILE", "/does/not/exist.pem")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/does/not/exist.pem")
    called: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called.append(request.url.host)
        return httpx.Response(200, content=b"{}")

    transport = HttpxSyncTransport(httpx_transport=httpx.MockTransport(handler))
    try:
        response = transport.send(
            PreparedRequest(
                method="GET",
                url="https://api.example/api/v1/items",
                headers={},
                content=None,
                timeout=Timeout(),
            )
        )
        assert transport._client._trust_env is False
        assert transport._client._mounts == {}
    finally:
        transport.close()
    assert response.status_code == 200
    assert called == ["api.example"]

    # Without a MockTransport, trust_env=True would read SSL_CERT_FILE here
    # and raise FileNotFoundError (and would install proxy mounts).
    real_transport = HttpxSyncTransport()
    try:
        assert real_transport._client._trust_env is False
        assert real_transport._client._mounts == {}
    finally:
        real_transport.close()


def test_httpx_sync_transport_bounds_response_size() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"12345")

    transport = HttpxSyncTransport(
        max_response_bytes=4, httpx_transport=httpx.MockTransport(handler)
    )
    try:
        with pytest.raises(ResponseTooLargeError) as caught:
            transport.send(_prepared())
    finally:
        transport.close()
    assert caught.value.status == 200
    assert caught.value.code == "response_too_large"


async def test_httpx_async_transport_bounds_response_size() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"12345")

    transport = HttpxAsyncTransport(
        max_response_bytes=4, httpx_async_transport=httpx.MockTransport(handler)
    )
    try:
        with pytest.raises(ResponseTooLargeError):
            await transport.send(_prepared())
    finally:
        await transport.aclose()


def test_response_size_limit_boundary_and_validation() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"1234")

    transport = HttpxSyncTransport(
        max_response_bytes=4, httpx_transport=httpx.MockTransport(handler)
    )
    try:
        assert transport.send(_prepared()).content == b"1234"
    finally:
        transport.close()
    assert DEFAULT_MAX_RESPONSE_BYTES <= MAX_RESPONSE_BYTES
    for value in (0, -1, True, "4", MAX_RESPONSE_BYTES + 1):
        with pytest.raises(ConfigurationError):
            HttpxSyncTransport(max_response_bytes=value)  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError):
            HttpxAsyncTransport(max_response_bytes=value)  # type: ignore[arg-type]


def test_httpx_sync_transport_never_replays_cookies() -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("cookie"))
        if len(seen) == 1:
            return httpx.Response(200, headers={"set-cookie": "session=secret; Path=/"})
        return httpx.Response(200)

    transport = HttpxSyncTransport(httpx_transport=httpx.MockTransport(handler))
    transport._client.cookies.set("preloaded", "secret")
    try:
        transport.send(_prepared())
        assert dict(transport._client.cookies) == {}
        transport.send(_prepared())
        assert dict(transport._client.cookies) == {}
    finally:
        transport.close()
    assert seen == [None, None]


async def test_env_proxy_does_not_alter_async_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("SSL_CERT_FILE", "/does/not/exist.pem")
    called: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        called.append(request.url.host)
        return httpx.Response(200, content=b"{}")

    transport = HttpxAsyncTransport(httpx_async_transport=httpx.MockTransport(handler))
    try:
        response = await transport.send(_prepared())
        assert transport._client._trust_env is False
        assert transport._client._mounts == {}
    finally:
        await transport.aclose()
    assert response.status_code == 200
    assert called == ["api.example"]

    real_async = HttpxAsyncTransport()
    try:
        assert real_async._client._trust_env is False
        assert real_async._client._mounts == {}
    finally:
        await real_async.aclose()


async def test_httpx_async_transport_never_replays_cookies() -> None:
    seen: list[str | None] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("cookie"))
        if len(seen) == 1:
            return httpx.Response(200, headers={"set-cookie": "session=secret; Path=/"})
        return httpx.Response(200)

    transport = HttpxAsyncTransport(httpx_async_transport=httpx.MockTransport(handler))
    transport._client.cookies.set("preloaded", "secret")
    try:
        await transport.send(_prepared())
        assert dict(transport._client.cookies) == {}
        await transport.send(_prepared())
        assert dict(transport._client.cookies) == {}
    finally:
        await transport.aclose()
    assert seen == [None, None]


TEST_CA_PEM = """-----BEGIN CERTIFICATE-----
MIIDETCCAfmgAwIBAgIUFQ+lIQvWRtyjoLMtR96GeUnLoQcwDQYJKoZIhvcNAQEL
BQAwGDEWMBQGA1UEAwwNUXVvaW4gVGVzdCBDQTAeFw0yNzAxMDIxMDA1NDJaFw0z
NjEyMzAxMDA1NDJaMBgxFjAUBgNVBAMMDVF1b2luIFRlc3QgQ0EwggEiMA0GCSqG
SIb3DQEBAQUAA4IBDwAwggEKAoIBAQDo9O/y+eSnicvf7w9ZmPIkql13fDKZ8dG6
faZwhRc1UmBPJaWp6LOdAG5H8RBMIPYp8rqQK7jiAqKKzuP/lmAqz4VnVAJVTLwX
9IaSW3ovGgRsnLhjDBNkysyQbgXNozAhbqwqj6ELScODMgf5kRTUvX1KKz9fKM9X
nQxEdX56Hf1JgNKwXj5X6NYtIhNW9iqfz+YKOooQvQd7YSf1X0vDvSfjGQDTjvR4
T0wqvLIReiz6tECEeN5T7YYhXlOvQ9X24B6uXSOMrMjEpmxEz5hiTyr3uogq1UMi
EI5HOzBZyESBiOugBMMSHkP7iz91rE35urbYv+KFa9IVrLAOZokvAgMBAAGjUzBR
MB0GA1UdDgQWBBQUqV1fWHB0l7M4M8cik/Gf0PYHSDAfBgNVHSMEGDAWgBQUqV1f
WHB0l7M4M8cik/Gf0PYHSDAPBgNVHRMBAf8EBTADAQH/MA0GCSqGSIb3DQEBCwUA
A4IBAQCZQZJVcjFXyJ8UUxEZURiVWKaG0tQVKkcxYsR6b4Y+7iPqjxXXOw1cMJcJ
u/TB/4R0eP2N9ZkJGTtd+i0R0agsQJ/GlgUYf5DZxGnYYxSqSF4nII6oyxcPhAAG
tvnTjsAtXfy2CD/TYnM185Gv+UgifocJirJoReQsvnK7UdBii3YgANINDhbhVoxF
kG/O+H73al0hHchERobVupH95hp10fHdzFJvNPHBb5MmirOF8HeVQTWm9+x+AoK1
hke+V151nC2jixCOkYp+DAMlQX90zHnbS9pyHqyKpmenaTSMtt8dK3cB0qNbcFYM
TgJ4oVGd9YnuHYFKDil9rshHdSDk
-----END CERTIFICATE-----
"""


def _write_ca_bundle(tmp_path: Path) -> Path:
    path = tmp_path / "ca-bundle.pem"
    path.write_text(TEST_CA_PEM, encoding="utf-8")
    return path


def _assert_verifying_context(verify: object) -> ssl.SSLContext:
    assert isinstance(verify, ssl.SSLContext)
    assert verify.verify_mode == ssl.CERT_REQUIRED
    assert verify.check_hostname is True
    return verify


def test_httpx_sync_transport_accepts_explicit_ca_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _write_ca_bundle(tmp_path)
    captured: dict[str, object] = {}
    real_client = httpx.Client

    def fake_client(**kwargs: object) -> httpx.Client:
        captured.update(kwargs)
        return real_client(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "Client", fake_client)
    transport = HttpxSyncTransport(ca_bundle=bundle)
    try:
        context = _assert_verifying_context(captured["verify"])
        assert captured["trust_env"] is False
        assert captured["follow_redirects"] is False
        assert context.get_ca_certs()
    finally:
        transport.close()


async def test_httpx_async_transport_accepts_explicit_ca_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _write_ca_bundle(tmp_path)
    captured: dict[str, object] = {}
    real_async_client = httpx.AsyncClient

    def fake_async_client(**kwargs: object) -> httpx.AsyncClient:
        captured.update(kwargs)
        return real_async_client(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "AsyncClient", fake_async_client)
    transport = HttpxAsyncTransport(ca_bundle=str(bundle))
    try:
        context = _assert_verifying_context(captured["verify"])
        assert captured["trust_env"] is False
        assert captured["follow_redirects"] is False
        assert context.get_ca_certs()
    finally:
        await transport.aclose()


def test_httpx_transports_accept_pathlike_ca_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _write_ca_bundle(tmp_path)
    sync_kwargs: dict[str, object] = {}
    async_kwargs: dict[str, object] = {}
    real_client = httpx.Client
    real_async_client = httpx.AsyncClient

    def fake_client(**kwargs: object) -> httpx.Client:
        sync_kwargs.update(kwargs)
        return real_client(**kwargs)  # type: ignore[arg-type]

    def fake_async_client(**kwargs: object) -> httpx.AsyncClient:
        async_kwargs.update(kwargs)
        return real_async_client(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "Client", fake_client)
    monkeypatch.setattr(httpx, "AsyncClient", fake_async_client)

    sync_transport = HttpxSyncTransport(ca_bundle=Path(bundle))
    try:
        _assert_verifying_context(sync_kwargs["verify"])
    finally:
        sync_transport.close()

    async def run() -> None:
        transport = HttpxAsyncTransport(ca_bundle=Path(bundle))
        try:
            _assert_verifying_context(async_kwargs["verify"])
        finally:
            await transport.aclose()

    asyncio.run(run())


def test_httpx_transports_reject_missing_ca_bundle(tmp_path: Path) -> None:
    missing = tmp_path / "missing.pem"
    with pytest.raises(ConfigurationError, match="ca_bundle"):
        HttpxSyncTransport(ca_bundle=missing)
    with pytest.raises(ConfigurationError, match="ca_bundle"):
        HttpxAsyncTransport(ca_bundle=missing)


def test_httpx_transports_reject_non_file_ca_bundle(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="ca_bundle"):
        HttpxSyncTransport(ca_bundle=tmp_path)
    with pytest.raises(ConfigurationError, match="ca_bundle"):
        HttpxAsyncTransport(ca_bundle=tmp_path)


def test_httpx_transports_reject_invalid_ca_bundle(tmp_path: Path) -> None:
    invalid = tmp_path / "bad.pem"
    invalid.write_text("not a pem", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="ca_bundle"):
        HttpxSyncTransport(ca_bundle=invalid)
    with pytest.raises(ConfigurationError, match="ca_bundle"):
        HttpxAsyncTransport(ca_bundle=invalid)


def test_httpx_transports_reject_empty_ca_bundle_path() -> None:
    with pytest.raises(ConfigurationError, match="ca_bundle"):
        HttpxSyncTransport(ca_bundle="")
    with pytest.raises(ConfigurationError, match="ca_bundle"):
        HttpxAsyncTransport(ca_bundle="")


def test_httpx_sync_transport_ca_bundle_ignores_ssl_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", "/does/not/exist.pem")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/does/not/exist.pem")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    called: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called.append(request.url.host)
        return httpx.Response(200, content=b"{}")

    transport = HttpxSyncTransport(
        ca_bundle=_write_ca_bundle(tmp_path),
        httpx_transport=httpx.MockTransport(handler),
    )
    try:
        response = transport.send(_prepared())
        assert transport._client._trust_env is False
        assert isinstance(transport._client._transport, httpx.MockTransport)
    finally:
        transport.close()
    assert response.status_code == 200
    assert called == ["api.example"]


async def test_httpx_async_transport_ca_bundle_ignores_ssl_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", "/does/not/exist.pem")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/does/not/exist.pem")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    called: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        called.append(request.url.host)
        return httpx.Response(200, content=b"{}")

    transport = HttpxAsyncTransport(
        ca_bundle=_write_ca_bundle(tmp_path),
        httpx_async_transport=httpx.MockTransport(handler),
    )
    try:
        response = await transport.send(_prepared())
        assert transport._client._trust_env is False
        assert isinstance(transport._client._transport, httpx.MockTransport)
    finally:
        await transport.aclose()
    assert response.status_code == 200
    assert called == ["api.example"]


def test_httpx_sync_transport_default_verify_remains_bool_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    real_client = httpx.Client

    def fake_client(**kwargs: object) -> httpx.Client:
        captured.update(kwargs)
        return real_client(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "Client", fake_client)
    transport = HttpxSyncTransport()
    try:
        assert captured["verify"] is True
        assert captured["trust_env"] is False
    finally:
        transport.close()


async def test_httpx_async_transport_default_verify_remains_bool_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    real_async_client = httpx.AsyncClient

    def fake_async_client(**kwargs: object) -> httpx.AsyncClient:
        captured.update(kwargs)
        return real_async_client(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "AsyncClient", fake_async_client)
    transport = HttpxAsyncTransport()
    try:
        assert captured["verify"] is True
        assert captured["trust_env"] is False
    finally:
        await transport.aclose()
