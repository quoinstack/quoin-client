"""RFC 9457 parsing, the error hierarchy, configurable mapping and redaction."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from email.utils import format_datetime

import pytest

from quoin_client.errors import (
    DEFAULT_ERROR_MAPPER,
    RETRYABLE_STATUSES,
    AuthenticationError,
    ClientError,
    ConfigurationError,
    ConflictError,
    ErrorMapper,
    ErrorMappingContext,
    FieldError,
    NetworkError,
    NotFoundError,
    PermissionDeniedError,
    PluginError,
    Problem,
    ProtocolError,
    RateLimitedError,
    ResponseTooLargeError,
    ServerError,
    StatusError,
    TimeoutError,
    TransportError,
    ValidationFailedError,
    error_family,
    error_from_response,
    parse_field_errors,
    parse_problem,
    parse_retry_after,
    problem_from_payload,
    redact_error,
)
from quoin_client.redaction import Redactor


def _problem_bytes(**overrides: object) -> bytes:
    payload: dict[str, object] = {
        "type": "about:blank",
        "title": "Conflict",
        "status": 409,
        "detail": "stale version",
        "code": "version_conflict",
        "request_id": "body-req",
        "errors": [
            {"field": "version", "code": "outdated", "detail": "must be 3"},
            {"field": "version", "code": "outdated", "detail": "must be 3"},
            {"field": "name", "detail": "too long"},
            {"field": "name", "detail": ""},
            {"field": "", "detail": "ignored"},
            "bad",
        ],
        "blockers": ["locked", "", 3],
        "extra": {"token": "secret"},
    }
    payload.update(overrides)
    return json.dumps(payload).encode("utf-8")


def test_parse_problem_reads_rfc_fields_and_extensions() -> None:
    problem = parse_problem(_problem_bytes(), request_id="header-req")
    assert problem is not None
    assert problem.code == "version_conflict"
    assert problem.detail == "stale version"
    assert problem.status == 409
    assert problem.title == "Conflict"
    assert problem.type == "about:blank"
    assert problem.instance is None
    assert problem.request_id == "body-req"
    assert problem.errors == (
        FieldError("version", "outdated", "must be 3"),
        FieldError("version", "outdated", "must be 3"),
        FieldError("name", "", "too long"),
    )
    assert problem.blockers == ("locked",)
    assert problem.extensions == {"extra": {"token": "secret"}}
    assert problem.fields() == {"version": ["must be 3"], "name": ["too long"]}
    assert problem.errors[0].message == "must be 3"


def test_parse_problem_handles_fallbacks() -> None:
    assert parse_problem(b"") is None
    assert parse_problem(b"not json") is None
    assert parse_problem(b"[]") is None
    assert parse_problem(b'{"unrelated": 1}') is None
    from_title = parse_problem(b'{"title": "Oops"}', status=500)
    assert from_title is not None
    assert from_title.detail == "Oops"
    assert from_title.status == 500
    bare = parse_problem(b'{"detail": "boom", "status": true, "errors": "bad"}', status=502)
    assert bare is not None
    assert bare.detail == "boom"
    assert bare.status == 502
    assert bare.errors == ()
    no_status = problem_from_payload({"detail": "x"})
    assert no_status is not None
    assert no_status.detail == "x"
    assert no_status.status is None


def test_parse_field_errors_lenient() -> None:
    assert parse_field_errors(None) == ()
    assert parse_field_errors("bad") == ()
    assert parse_field_errors([{"field": "a", "code": 1, "detail": "b"}]) == (
        FieldError("a", "", "b"),
    )


def test_base_error_attributes_and_rendering() -> None:
    error = ClientError(
        "boom",
        code="boom_code",
        status=400,
        title="Bad",
        type="about:blank",
        instance="/x",
        request_id="req-1",
        fields={"name": ["required", "required"]},
        blockers=("blocked",),
    )
    assert error.message == "boom"
    assert error.detail == "boom"
    assert error.fields == {"name": ["required"]}
    assert error.errors == (FieldError("name", "", "required"),)
    assert "boom (boom_code; HTTP 400; request_id=req-1)" == str(error)
    assert "ClientError('boom'" in repr(error)
    assert "req-1" in repr(error)
    error.detail = "changed"
    assert error.message == "changed"
    assert error.args == ("changed",)


def test_base_error_from_problem_uses_problem_values() -> None:
    problem = Problem(
        code="c",
        detail="d",
        status=422,
        title="T",
        request_id="rid",
        errors=(FieldError("f", "x", "bad"),),
        blockers=("b",),
    )
    error = ClientError("ignored", problem=problem)
    assert error.message == "d"
    assert error.code == "c"
    assert error.status == 422
    assert error.title == "T"
    assert error.request_id == "rid"
    assert error.errors == (FieldError("f", "x", "bad"),)
    assert error.blockers == ("b",)
    assert error.problem is problem


@pytest.mark.parametrize(
    ("status", "expected", "code"),
    [
        (401, AuthenticationError, "authentication_failed"),
        (403, PermissionDeniedError, "permission_denied"),
        (404, NotFoundError, "not_found"),
        (409, ConflictError, "conflict"),
        (400, ValidationFailedError, "validation_failed"),
        (422, ValidationFailedError, "validation_failed"),
        (429, RateLimitedError, "rate_limited"),
        (500, ServerError, "server_error"),
        (503, ServerError, "server_error"),
        (418, ClientError, "teapot"),
    ],
)
def test_default_mapper_maps_statuses(status: int, expected: type[ClientError], code: str) -> None:
    error = error_from_response(
        status=status,
        content=_problem_bytes(code=code, detail=f"msg {status}", status=status),
        headers={"X-Request-ID": "header-req", "Retry-After": "2.5"},
    )
    assert type(error) is expected
    assert error.status == status
    assert error.code == code
    assert error.message == f"msg {status}"
    assert error.request_id == "body-req"
    assert error.retryable is (status in RETRYABLE_STATUSES)
    assert error.retry_after == 2.5
    if isinstance(error, RateLimitedError):
        assert error.retry_after == 2.5


def test_mapper_uses_problem_request_id_or_header_and_status_fallback() -> None:
    error = error_from_response(
        status=404,
        content=b'{"detail": "missing"}',
        headers={"x-request-id": "header-req"},
    )
    assert isinstance(error, NotFoundError)
    assert error.code == "http_404"
    assert error.message == "missing"
    assert error.request_id == "header-req"
    assert error.retryable is False
    assert error.problem is not None
    assert error.problem.request_id == "header-req"


def test_mapper_lenient_and_strict_malformed_bodies() -> None:
    lenient = error_from_response(status=503, content=b"not-json")
    assert type(lenient) is ServerError
    assert lenient.code == "http_503"
    assert lenient.message == "HTTP 503"
    assert lenient.retryable is True
    strict = error_from_response(
        status=503,
        content=b"not-json",
        headers={"x-request-id": "req-1"},
        strict_problem=True,
    )
    assert isinstance(strict, ProtocolError)
    assert strict.code == "protocol_error"
    assert strict.status == 503
    assert strict.request_id == "req-1"
    assert strict.retryable is True
    strict_ok = error_from_response(
        status=418, content=_problem_bytes(status=418, code="teapot"), strict_problem=True
    )
    assert strict_ok.code == "teapot"


def test_mapper_status_and_code_overrides() -> None:
    class CustomConflict(ConflictError):
        default_code = "custom_conflict"

    mapper = ErrorMapper(
        status_overrides={410: NotFoundError},
        code_overrides={(409, "version_conflict"): CustomConflict},
    )
    code_specific = mapper.from_response(
        status=409, content=_problem_bytes(code="version_conflict")
    )
    assert isinstance(code_specific, CustomConflict)
    other_409 = mapper.from_response(status=409, content=_problem_bytes(code="other"))
    assert type(other_409) is ConflictError
    gone = mapper.from_response(status=410, content=b"")
    assert type(gone) is NotFoundError


def test_mapper_hook_can_return_custom_error_or_fall_through() -> None:
    seen: list[ErrorMappingContext] = []

    def hook(ctx: ErrorMappingContext) -> ClientError | None:
        seen.append(ctx)
        if ctx.status == 418:
            return ClientError("teapot", code="teapot", status=ctx.status)
        return None

    mapper = ErrorMapper(hook=hook)
    custom = mapper.from_response(status=418, content=_problem_bytes(status=418, code="x"))
    assert custom.code == "teapot"
    assert seen[-1].problem is not None
    fallback = mapper.from_response(status=404, content=b"{}")
    assert isinstance(fallback, NotFoundError)


def test_mapper_time_and_date_retry_after() -> None:
    now = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC).timestamp()
    future = format_datetime(datetime(2026, 1, 1, 0, 0, 10, tzinfo=UTC), usegmt=True)
    past = format_datetime(datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC), usegmt=True)
    mapper = ErrorMapper(now=lambda: now)
    error = mapper.from_response(
        status=429, headers={"Retry-After": future}, content=_problem_bytes(status=429, code="r")
    )
    assert isinstance(error, RateLimitedError)
    assert error.retry_after == 10.0
    assert parse_retry_after(past, now=now) == 0.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("-1") is None
    assert parse_retry_after("nan") is None
    assert parse_retry_after("not-a-date") is None
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT", now=now) == 0.0
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00", now=now) is None
    assert problem_from_payload({"title": ""}) is not None
    assert problem_from_payload({"title": ""}).detail == ""  # type: ignore[union-attr]


def test_error_mapper_configuration_and_family_validation() -> None:
    with pytest.raises(ConfigurationError):
        ErrorMapper(base=ClientError, family=error_family())
    with pytest.raises(TypeError):
        error_family(object)  # type: ignore[arg-type]
    family = error_family()
    assert family.base is ClientError
    assert family.status_class(401) is AuthenticationError
    assert family.status_class(403) is PermissionDeniedError
    assert family.status_class(404) is NotFoundError
    assert family.status_class(409) is ConflictError
    assert family.status_class(422) is ValidationFailedError
    assert family.status_class(429) is RateLimitedError
    assert family.status_class(503) is ServerError
    assert family.status_class(418) is ClientError


def test_custom_base_error_family_keeps_app_names_and_shared_types() -> None:
    class AppClientError(ClientError):
        default_code = "app_client_error"

    family = error_family(AppClientError)
    assert error_family(AppClientError) is family
    assert issubclass(family.not_found, AppClientError)
    assert issubclass(family.not_found, NotFoundError)
    assert family.not_found.default_code == "not_found"
    error = ErrorMapper(base=AppClientError).from_response(
        status=404, content=_problem_bytes(status=404, code="missing")
    )
    assert isinstance(error, AppClientError)
    assert isinstance(error, NotFoundError)
    assert error.code == "missing"
    rate = ErrorMapper(base=AppClientError).from_response(
        status=429, content=b"{}", headers={"Retry-After": "1"}
    )
    assert isinstance(rate, AppClientError)
    assert isinstance(rate, RateLimitedError)
    assert rate.retry_after == 1.0
    timeout_error = ErrorMapper(base=AppClientError).transport("slow", timeout=True)
    assert isinstance(timeout_error, AppClientError)
    assert isinstance(timeout_error, TimeoutError)
    protocol_error = ErrorMapper(base=AppClientError).protocol("bad")
    assert isinstance(protocol_error, AppClientError)
    assert isinstance(protocol_error, ProtocolError)
    plugin_error = family.plugin("failed", plugin_id="p")
    assert isinstance(plugin_error, AppClientError)
    assert isinstance(plugin_error, PluginError)


def test_error_from_response_convenience_error_cls_and_hook() -> None:
    class AppClientError(ClientError):
        pass

    error = error_from_response(
        status=404,
        content=_problem_bytes(status=404, code="missing"),
        error_cls=AppClientError,
    )
    assert isinstance(error, AppClientError)
    assert isinstance(error, NotFoundError)
    mapped = error_from_response(
        status=418,
        content=b"{}",
        hook=lambda ctx: ClientError("custom", code="custom", status=ctx.status),
    )
    assert mapped.code == "custom"
    assert DEFAULT_ERROR_MAPPER.from_response(status=404, content=b"{}").status == 404
    via_mapper = error_from_response(
        status=418, content=b"{}", mapper=ErrorMapper(base=AppClientError)
    )
    assert isinstance(via_mapper, AppClientError)

    class MyAuth(AuthenticationError):
        pass

    self_family = error_family(MyAuth)
    assert issubclass(self_family.authentication, MyAuth)


def test_hierarchy_defaults_and_metadata() -> None:
    assert isinstance(ConfigurationError("x"), ClientError)
    assert ConfigurationError("x").code == "configuration_error"
    assert isinstance(NetworkError("x"), TransportError)
    assert NetworkError("x").retryable is True
    assert TimeoutError("x").code == "timeout"
    assert isinstance(TimeoutError("x"), TransportError)
    assert isinstance(AuthenticationError("x"), StatusError)
    assert isinstance(ServerError("x"), StatusError)
    assert RateLimitedError("x").retry_after is None
    assert RateLimitedError("x", retry_after=3.0, retryable=False).retryable is False
    plugin_error = PluginError("x", plugin_id="auth")
    assert plugin_error.plugin_id == "auth"
    assert isinstance(ResponseTooLargeError("x"), ProtocolError)
    assert ResponseTooLargeError("x").code == "response_too_large"


def test_redact_error_scrubs_every_text_field_and_notes() -> None:
    secret = "super-secret-token-value"
    problem = Problem(
        code=f"code-{secret}",
        detail=f"detail {secret}",
        status=400,
        title=f"title {secret}",
        type=f"type-{secret}",
        instance=f"/instance/{secret}",
        request_id=f"problem-req-{secret}",
        errors=(FieldError(f"field-{secret}", f"code-{secret}", f"field {secret}"),),
        blockers=(f"blocked {secret}",),
        extensions={"nested": [f"value {secret}"]},
    )
    error = ClientError(
        f"message {secret}",
        code=f"error-code-{secret}",
        problem=problem,
        title=f"title {secret}",
        type=f"error-type-{secret}",
        instance=f"/instance/{secret}",
        request_id=f"req-{secret}",
        errors=(FieldError(f"field-{secret}", f"fieldcode-{secret}", f"field {secret}"),),
        blockers=(f"error-blocked {secret}",),
    )
    error.add_note(f"note {secret}")
    redacted = redact_error(error, Redactor([secret]))
    assert redacted is error
    for value in (
        error.message,
        error.args[0],
        error.code,
        error.title,
        error.type,
        error.instance,
        error.request_id,
        error.errors[0].field,
        error.errors[0].code,
        error.errors[0].detail,
        error.blockers[0],
        error.problem.code,
        error.problem.detail,
        error.problem.title,
        error.problem.type,
        error.problem.instance,
        error.problem.request_id,
        error.problem.errors[0].field,
        error.problem.errors[0].code,
        error.problem.errors[0].detail,
        error.problem.blockers[0],
        error.problem.extensions["nested"][0],
    ):
        assert value is not None
        assert secret not in value
    notes = getattr(error, "__notes__", [])
    assert notes and all(secret not in note for note in notes)
    assert "detail secret" not in str(error)
