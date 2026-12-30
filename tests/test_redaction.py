"""Secret, header and text redaction."""

from __future__ import annotations

import re

import pytest
from pydantic import SecretStr

from quoin_client.redaction import (
    REDACTED,
    SENSITIVE_HEADERS,
    Redactor,
    redact_headers,
    redact_text,
)


def test_redact_headers_replaces_credential_headers_only() -> None:
    headers = {
        "Authorization": "Bearer secret",
        "Cookie": "session=abc",
        "Set-Cookie": "session=def",
        "X-API-Key": "key",
        "Idempotency-Key": "idem",
        "Accept": "application/json",
    }
    redacted = redact_headers(headers)
    assert redacted["Authorization"] == REDACTED
    assert redacted["Cookie"] == REDACTED
    assert redacted["Set-Cookie"] == REDACTED
    assert redacted["X-API-Key"] == REDACTED
    assert redacted["Idempotency-Key"] == REDACTED
    assert redacted["Accept"] == "application/json"
    assert "authorization" in SENSITIVE_HEADERS


def test_redact_headers_custom_sensitive_set() -> None:
    assert redact_headers({"X-Custom": "v", "Accept": "a"}, sensitive={"x-custom"}) == {
        "X-Custom": REDACTED,
        "Accept": "a",
    }


@pytest.mark.parametrize(
    ("text", "secret_fragment"),
    [
        ("token dsp_ABCDEFGH12345678", "dsp_ABCDEFGH12345678"),
        ("token dos_ABCDEFGH12345678", "dos_ABCDEFGH12345678"),
        ("token plg_ABCDEFGH12345678", "plg_ABCDEFGH12345678"),
        ("token amp_ABCDEFGH12345678", "amp_ABCDEFGH12345678"),
        ("token mcpapi_ABCDEFGH12345678", "mcpapi_ABCDEFGH12345678"),
        ("token mcpk_ABCDEFGH12345678", "mcpk_ABCDEFGH12345678"),
        ("Authorization: Bearer abc.def.ghi", "abc.def.ghi"),
        ("api_key=super-secret", "super-secret"),
        ("Cookie: session=deadbeef", "deadbeef"),
        ("refresh_token=abcd1234", "abcd1234"),
        ("ghp_0123456789abcdefghij", "ghp_0123456789abcdefghij"),
        ("see https://user:hunter2@example.com/x", "hunter2"),
        ("proxy-authorization: Basic xyz", "xyz"),
    ],
)
def test_redaction_removes_token_shapes(text: str, secret_fragment: str) -> None:
    redacted = redact_text(text)
    assert secret_fragment not in redacted
    assert REDACTED in redacted


def test_redaction_removes_configured_secrets_longest_first() -> None:
    assert redact_text("xxabcdefyy", secrets=[SecretStr("abcdef"), "abc"]) == f"xx{REDACTED}yy"
    assert redact_text("nothing here") == "nothing here"


def test_redactor_merges_secrets_and_custom_patterns() -> None:
    first = Redactor(["secret-one"], patterns=[(re.compile("foo"), "bar")])
    second = Redactor(["secret-two"], patterns=[(re.compile("baz"), "qux")])
    merged = first.merged_with(second)
    assert merged.redact("secret-one secret-two foo baz") == f"{REDACTED} {REDACTED} bar qux"
    assert set(merged.secrets) == {"secret-one", "secret-two"}


def test_redactor_redact_data_handles_nested_shapes() -> None:
    redactor = Redactor(["secret"])
    payload = {
        "a": "xsecretx",
        "b": ["secret", ("secret", 1)],
        "c": {"d": "ok"},
        "e": 3,
    }
    assert redactor.redact_data(payload) == {
        "a": f"x{REDACTED}x",
        "b": [REDACTED, (REDACTED, 1)],
        "c": {"d": "ok"},
        "e": 3,
    }


def test_redactor_redact_headers_and_ignores_empty_secrets() -> None:
    redactor = Redactor(["", SecretStr("")])
    assert redactor.secrets == ()
    assert redactor.redact_headers({"authorization": "Bearer x"}) == {"authorization": REDACTED}
