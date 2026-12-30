"""Testing helpers: builders, fake transports, clock and sleepers."""

from __future__ import annotations

import json

import pytest

from quoin_client.testing import (
    AsyncFakeSleeper,
    AsyncFakeTransport,
    AsyncRecordedTransport,
    FakeClock,
    FakeSleeper,
    FakeTransport,
    RecordedTransport,
    make_problem,
    make_response,
)
from quoin_client.transport import PreparedRequest, Timeout


def _request() -> PreparedRequest:
    return PreparedRequest(
        method="GET",
        url="https://api.example/api/v1/items",
        headers={"Accept": "application/json"},
        content=None,
        timeout=Timeout(),
    )


def test_make_response_variants() -> None:
    response = make_response(200, {"a": 1}, headers={"X-Request-ID": "rid"})
    assert response.status_code == 200
    assert response.request_id == "rid"
    assert response.headers["content-type"] == "application/json"
    assert json.loads(response.content) == {"a": 1}
    empty = make_response(204)
    assert empty.content == b""
    assert empty.request_id is None
    raw = make_response(200, content=b"raw")
    assert raw.content == b"raw"
    with pytest.raises(ValueError):
        make_response(200, json={"a": 1}, content=b"raw")


def test_make_problem_variants() -> None:
    problem = make_problem(
        409,
        code="version_conflict",
        detail="stale",
        errors=[{"field": "version", "code": "old", "detail": "must be 3"}],
        blockers=["locked"],
        request_id="rid",
        headers={"x-extra": "1"},
        extensions={"trace_id": "t-1"},
    )
    payload = json.loads(problem.content)
    assert problem.headers["content-type"] == "application/problem+json"
    assert problem.headers["x-request-id"] == "rid"
    assert problem.headers["x-extra"] == "1"
    assert problem.request_id == "rid"
    assert payload == {
        "type": "about:blank",
        "title": "HTTP 409",
        "status": 409,
        "detail": "stale",
        "code": "version_conflict",
        "errors": [{"field": "version", "code": "old", "detail": "must be 3"}],
        "blockers": ["locked"],
        "request_id": "rid",
        "trace_id": "t-1",
    }
    defaults = make_problem(404)
    default_payload = json.loads(defaults.content)
    assert default_payload["code"] == "http_404"
    assert default_payload["detail"] == "HTTP 404"
    assert defaults.request_id is None


def test_fake_transport_sync_queue_exhaustion_and_close() -> None:
    ok = make_response(200, {})
    error = ConnectionError("reset")
    transport = FakeTransport([ok, error])
    assert transport.send(_request()) is ok
    with pytest.raises(ConnectionError):
        transport.send(_request())
    with pytest.raises(AssertionError, match="no scripted response"):
        transport.send(_request())
    extra = make_response(201, {})
    transport.queue(extra)
    assert transport.send(_request()) is extra
    assert len(transport.requests) == 4
    transport.close()
    assert transport.closed is True


async def test_fake_transport_async_queue_exhaustion_and_close() -> None:
    ok = make_response(200, {})
    error = ConnectionError("reset")
    transport = AsyncFakeTransport([ok, error])
    assert await transport.send(_request()) is ok
    with pytest.raises(ConnectionError):
        await transport.send(_request())
    with pytest.raises(AssertionError, match="no scripted response"):
        await transport.send(_request())
    extra = make_response(201, {})
    transport.queue(extra)
    assert await transport.send(_request()) is extra
    assert len(transport.requests) == 4
    await transport.aclose()
    assert transport.closed is True


def test_recorded_transport_sync() -> None:
    response = make_response(200, {})
    inner = FakeTransport([response])
    recorded = RecordedTransport(inner)
    assert recorded.send(_request()) is response
    assert len(recorded.requests) == 1
    assert recorded.responses == [response]
    recorded.close()
    assert inner.closed is True


async def test_recorded_transport_async() -> None:
    response = make_response(200, {})
    inner = AsyncFakeTransport([response])
    recorded = AsyncRecordedTransport(inner)
    assert await recorded.send(_request()) is response
    assert len(recorded.requests) == 1
    assert recorded.responses == [response]
    await recorded.aclose()
    assert inner.closed is True


def test_fake_clock_validation() -> None:
    clock = FakeClock(5.0)
    assert clock() == 5.0
    assert clock.now == 5.0
    clock.advance(2.5)
    assert clock.now == 7.5
    with pytest.raises(ValueError):
        clock.advance(-1)


def test_fake_sleepers_record_and_advance_clock() -> None:
    clock = FakeClock()
    sleeper = FakeSleeper(clock)
    sleeper(0.5)
    sleeper.sleep(1.5)
    assert sleeper.sleeps == [0.5, 1.5]
    assert clock.now == 2.0
    no_clock = FakeSleeper()
    no_clock.sleep(1.0)
    assert no_clock.sleeps == [1.0]


async def test_async_fake_sleeper_records_and_advances_clock() -> None:
    clock = FakeClock()
    sleeper = AsyncFakeSleeper(clock)
    await sleeper(0.5)
    await sleeper.sleep(1.5)
    assert sleeper.sleeps == [0.5, 1.5]
    assert clock.now == 2.0
    no_clock = AsyncFakeSleeper()
    await no_clock.sleep(1.0)
    assert no_clock.sleeps == [1.0]
