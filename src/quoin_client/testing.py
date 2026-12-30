"""Deterministic test helpers for consumers of quoin-client.

No network and no real sleeps: fake transports record every prepared request
and return scripted raw responses, while a fake clock and recording sleepers
make retry timing deterministic.
"""

from __future__ import annotations

import json as json_module
from collections import deque
from collections.abc import Iterable, Mapping
from typing import Any

from .transport import (
    AsyncTransport,
    PreparedRequest,
    RawResponse,
    SyncTransport,
)

__all__ = [
    "AsyncFakeSleeper",
    "AsyncFakeTransport",
    "AsyncRecordedTransport",
    "FakeClock",
    "FakeSleeper",
    "FakeTransport",
    "RecordedTransport",
    "make_problem",
    "make_response",
]


def make_response(
    status: int,
    json: Any = None,
    headers: Mapping[str, str] | None = None,
    content: bytes | None = None,
) -> RawResponse:
    """Build a :class:`RawResponse` with a JSON body and sensible headers.

    ``json`` is serialized as UTF-8; ``None`` produces an empty body unless
    ``content`` is given explicitly. A ``x-request-id`` header is echoed into
    ``request_id`` like the real transports do.
    """
    if content is not None and json is not None:
        raise ValueError("pass either json or content, not both")
    response_headers: dict[str, str] = {"content-type": "application/json"}
    if headers:
        response_headers.update(headers)
    if content is not None:
        payload = content
    else:
        payload = b"" if json is None else json_module.dumps(json).encode("utf-8")
    request_id = next(
        (value for key, value in response_headers.items() if key.lower() == "x-request-id"),
        None,
    )
    return RawResponse(
        status_code=status,
        headers=response_headers,
        content=payload,
        request_id=request_id,
    )


def make_problem(
    status: int,
    *,
    code: str | None = None,
    detail: str | None = None,
    title: str | None = None,
    problem_type: str = "about:blank",
    errors: Iterable[Mapping[str, Any]] | None = None,
    blockers: Iterable[str] | None = None,
    request_id: str | None = None,
    headers: Mapping[str, str] | None = None,
    extensions: Mapping[str, Any] | None = None,
) -> RawResponse:
    """Build an RFC 9457 ``application/problem+json`` response for tests."""
    payload: dict[str, Any] = {
        "type": problem_type,
        "title": title if title is not None else f"HTTP {status}",
        "status": status,
        "detail": detail if detail is not None else f"HTTP {status}",
        "code": code if code is not None else f"http_{status}",
    }
    if errors is not None:
        payload["errors"] = [dict(entry) for entry in errors]
    if blockers is not None:
        payload["blockers"] = list(blockers)
    if request_id is not None:
        payload["request_id"] = request_id
    if extensions:
        for key, value in extensions.items():
            payload.setdefault(key, value)
    response_headers: dict[str, str] = {"content-type": "application/problem+json"}
    if request_id is not None:
        response_headers["x-request-id"] = request_id
    if headers:
        response_headers.update(headers)
    return RawResponse(
        status_code=status,
        headers=response_headers,
        content=json_module.dumps(payload).encode("utf-8"),
        request_id=next(
            (value for key, value in response_headers.items() if key.lower() == "x-request-id"),
            None,
        ),
    )


class FakeTransport:
    """Records requests and returns scripted responses in order.

    Items may be :class:`RawResponse` instances or exceptions; an exception is
    raised to simulate a transport failure. Running out of scripted responses
    is an assertion failure, not a silent empty response.
    """

    def __init__(self, responses: Iterable[RawResponse | BaseException] = ()) -> None:
        self.requests: list[PreparedRequest] = []
        self.closed = False
        self._responses: deque[RawResponse | BaseException] = deque(responses)

    def queue(self, *responses: RawResponse | BaseException) -> None:
        """Append more scripted outcomes."""
        self._responses.extend(responses)

    def send(self, request: PreparedRequest) -> RawResponse:
        self.requests.append(request)
        if not self._responses:
            raise AssertionError("FakeTransport has no scripted response left")
        outcome = self._responses.popleft()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def close(self) -> None:
        self.closed = True


class AsyncFakeTransport:
    """Awaitable variant of :class:`FakeTransport` for the async executor."""

    def __init__(self, responses: Iterable[RawResponse | BaseException] = ()) -> None:
        self.requests: list[PreparedRequest] = []
        self.closed = False
        self._responses: deque[RawResponse | BaseException] = deque(responses)

    def queue(self, *responses: RawResponse | BaseException) -> None:
        """Append more scripted outcomes."""
        self._responses.extend(responses)

    async def send(self, request: PreparedRequest) -> RawResponse:
        self.requests.append(request)
        if not self._responses:
            raise AssertionError("AsyncFakeTransport has no scripted response left")
        outcome = self._responses.popleft()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def aclose(self) -> None:
        self.closed = True


class RecordedTransport:
    """Wraps a sync transport and records every request and response."""

    def __init__(self, inner: SyncTransport) -> None:
        self._inner = inner
        self.requests: list[PreparedRequest] = []
        self.responses: list[RawResponse] = []

    def send(self, request: PreparedRequest) -> RawResponse:
        self.requests.append(request)
        response = self._inner.send(request)
        self.responses.append(response)
        return response

    def close(self) -> None:
        self._inner.close()


class AsyncRecordedTransport:
    """Wraps an async transport and records every request and response."""

    def __init__(self, inner: AsyncTransport) -> None:
        self._inner = inner
        self.requests: list[PreparedRequest] = []
        self.responses: list[RawResponse] = []

    async def send(self, request: PreparedRequest) -> RawResponse:
        self.requests.append(request)
        response = await self._inner.send(request)
        self.responses.append(response)
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


class FakeClock:
    """Deterministic monotonic clock for executor timing tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("seconds must be >= 0")
        self._now += seconds

    @property
    def now(self) -> float:
        return self._now


class FakeSleeper:
    """Sync recording sleeper; optionally advances a :class:`FakeClock`."""

    def __init__(self, clock: FakeClock | None = None) -> None:
        self.sleeps: list[float] = []
        self._clock = clock

    def __call__(self, seconds: float) -> None:
        self.sleep(seconds)

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if self._clock is not None:
            self._clock.advance(seconds)


class AsyncFakeSleeper:
    """Async recording sleeper; optionally advances a :class:`FakeClock`."""

    def __init__(self, clock: FakeClock | None = None) -> None:
        self.sleeps: list[float] = []
        self._clock = clock

    async def __call__(self, seconds: float) -> None:
        await self.sleep(seconds)

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if self._clock is not None:
            self._clock.advance(seconds)
