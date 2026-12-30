"""Pagination: normalize list responses and iterate with hard caps.

Supports three generic styles: offset/limit, page-number/limit and cursor.
Each helper accepts a raw ``RawResponse``, an ``OperationResult``-like object
(anything with ``data`` and optional ``headers``/``status``/``request_id``) or
a decoded payload. Iteration always has a hard row cap and stops on an empty
page, a repeated cursor, no further rows or the row limit, so it can never loop
forever.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from .errors import DEFAULT_ERROR_MAPPER, ClientError, ErrorMapper
from .transport import RawResponse

__all__ = [
    "DEFAULT_MAX_ROWS",
    "DEFAULT_PAGE_SIZE",
    "Page",
    "aiter_all",
    "aiter_cursor",
    "aiter_pages",
    "iter_all",
    "iter_cursor",
    "iter_pages",
]

#: A single logical listing never yields more than this by default.
DEFAULT_MAX_ROWS = 1000
DEFAULT_PAGE_SIZE = 100


@dataclass(frozen=True, slots=True)
class Page[T]:
    """One normalized page of a list response."""

    items: tuple[T, ...]
    total_count: int | None = None
    has_more: bool = False
    offset: int = 0
    limit: int | None = None
    next_cursor: str | None = None
    request_id: str | None = None

    @property
    def next_offset(self) -> int:
        """Offset to request for the following page."""
        return self.offset + len(self.items)

    @classmethod
    def from_response(
        cls,
        response: object,
        *,
        limit: int | None = None,
        offset: int = 0,
        items_key: str = "items",
        total_key: str | None = None,
        total_header: str = "x-total-count",
        allow_bare_array: bool = True,
        single_object: bool = False,
        auto_items: bool = False,
        probed: bool = True,
        mapper: ErrorMapper | None = None,
    ) -> Page[Any]:
        """Normalize an offset/page list response.

        ``items_key`` names the array inside an object envelope (ignored for a
        bare array). ``total_key`` selects a body total (``total_header`` wins
        over the body). Without ``total_key``, ``total_count`` then ``total``
        are checked. ``limit`` is the display page size; the response may have
        been requested with ``limit + 1`` rows (``probed=True``) to detect a
        further page. ``probed=False`` falls back to a full-page heuristic or
        the reported total.
        """
        payload, headers, status, request_id = _unwrap(response, mapper)
        payload = _as_payload(payload)
        items, body_total = _extract_items(
            payload,
            items_key=items_key,
            total_key=total_key,
            allow_bare_array=allow_bare_array,
            single_object=single_object,
            auto_items=auto_items,
            status=status,
            request_id=request_id,
            mapper=mapper,
        )
        total_count = _total_count(headers, body_total, total_header)
        has_more = False
        if limit is not None:
            has_more = len(items) > limit
            if has_more:
                items = items[:limit]
            if total_count is not None:
                has_more = has_more or offset + len(items) < total_count
            elif not probed and len(items) >= limit:
                has_more = True
        elif total_count is not None:
            has_more = offset + len(items) < total_count
        return cls(
            items=tuple(items),
            total_count=total_count,
            has_more=has_more,
            offset=offset,
            limit=limit,
            request_id=request_id,
        )

    @classmethod
    def from_cursor(
        cls,
        response: object,
        *,
        items_key: str = "items",
        cursor_key: str = "next_cursor",
        cursor_keys: tuple[str, ...] | None = None,
        allow_bare_array: bool = False,
        mapper: ErrorMapper | None = None,
    ) -> Page[Any]:
        """Normalize a cursor-paginated response."""
        payload, _headers, status, request_id = _unwrap(response, mapper)
        payload = _as_payload(payload)
        if isinstance(payload, (list, tuple)):
            if not allow_bare_array:
                raise _protocol(
                    mapper,
                    "cursor list response is an array, expected an object envelope.",
                    status,
                    request_id,
                )
            return cls(items=tuple(payload), request_id=request_id)
        if not isinstance(payload, Mapping):
            raise _protocol(
                mapper,
                "cursor list response is not an object envelope.",
                status,
                request_id,
            )
        items = payload.get(items_key)
        if not isinstance(items, (list, tuple)):
            raise _protocol(
                mapper,
                f"cursor list response has no {items_key!r} array.",
                status,
                request_id,
            )
        keys = cursor_keys if cursor_keys is not None else (cursor_key,)
        next_cursor: str | None = None
        for key in keys:
            if key not in payload:
                continue
            raw_cursor = payload.get(key)
            if raw_cursor is None:
                continue
            if not isinstance(raw_cursor, str):
                raise _protocol(
                    mapper,
                    f"cursor list response has a non-string {key!r}.",
                    status,
                    request_id,
                )
            next_cursor = raw_cursor or None
            break
        return cls(items=tuple(items), next_cursor=next_cursor, request_id=request_id)


def iter_all[T](
    fetch: Callable[[int, int], object],
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_rows: int = DEFAULT_MAX_ROWS,
    items_key: str = "items",
    total_key: str | None = None,
    total_header: str = "x-total-count",
    page_size_cap: int | None = None,
    probe: bool = True,
    allow_bare_array: bool = True,
    single_object: bool = False,
    auto_items: bool = False,
    mapper: ErrorMapper | None = None,
) -> Iterator[T]:
    """Yield every row of a ``limit``/``offset`` listing.

    ``fetch(offset, request_limit)`` performs the call and returns anything
    :meth:`Page.from_response` accepts. Iteration stops when the server reports
    no more rows, a page is empty, or ``max_rows`` rows were yielded.
    """
    _validate(page_size, max_rows, page_size_cap)
    offset = 0
    rows = 0
    while rows < max_rows:
        display_limit, request_limit = _limits(page_size, max_rows - rows, page_size_cap, probe)
        page = Page.from_response(
            fetch(offset, request_limit),
            limit=display_limit,
            offset=offset,
            items_key=items_key,
            total_key=total_key,
            total_header=total_header,
            allow_bare_array=allow_bare_array,
            single_object=single_object,
            auto_items=auto_items,
            probed=request_limit > display_limit,
            mapper=mapper,
        )
        remaining = max_rows - rows
        yield from page.items[:remaining]
        rows += len(page.items)
        offset = page.next_offset
        if not page.items or not page.has_more:
            return


async def aiter_all[T](
    fetch: Callable[[int, int], Awaitable[object]],
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_rows: int = DEFAULT_MAX_ROWS,
    items_key: str = "items",
    total_key: str | None = None,
    total_header: str = "x-total-count",
    page_size_cap: int | None = None,
    probe: bool = True,
    allow_bare_array: bool = True,
    single_object: bool = False,
    auto_items: bool = False,
    mapper: ErrorMapper | None = None,
) -> AsyncIterator[T]:
    """Async variant of :func:`iter_all` for an awaitable ``fetch``."""
    _validate(page_size, max_rows, page_size_cap)
    offset = 0
    rows = 0
    while rows < max_rows:
        display_limit, request_limit = _limits(page_size, max_rows - rows, page_size_cap, probe)
        page = Page.from_response(
            await fetch(offset, request_limit),
            limit=display_limit,
            offset=offset,
            items_key=items_key,
            total_key=total_key,
            total_header=total_header,
            allow_bare_array=allow_bare_array,
            single_object=single_object,
            auto_items=auto_items,
            probed=request_limit > display_limit,
            mapper=mapper,
        )
        remaining = max_rows - rows
        for item in page.items[:remaining]:
            yield item
        rows += len(page.items)
        offset = page.next_offset
        if not page.items or not page.has_more:
            return


def iter_pages[T](
    fetch: Callable[[int, int], object],
    *,
    start_page: int = 1,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_rows: int = DEFAULT_MAX_ROWS,
    items_key: str = "items",
    total_key: str | None = None,
    total_header: str = "x-total-count",
    page_size_cap: int | None = None,
    probe: bool = True,
    allow_bare_array: bool = True,
    single_object: bool = False,
    auto_items: bool = False,
    mapper: ErrorMapper | None = None,
) -> Iterator[T]:
    """Yield rows from a page-number based listing.

    ``fetch(page, request_limit)`` performs the call for ``page`` (starting at
    ``start_page``). Stops on an empty page, no further rows or ``max_rows``.
    """
    _validate(page_size, max_rows, page_size_cap)
    if isinstance(start_page, bool) or not isinstance(start_page, int) or start_page < 0:
        raise ValueError("start_page must be an integer >= 0")
    page_number = start_page
    rows = 0
    while rows < max_rows:
        display_limit, request_limit = _limits(page_size, max_rows - rows, page_size_cap, probe)
        page = Page.from_response(
            fetch(page_number, request_limit),
            limit=display_limit,
            offset=rows,
            items_key=items_key,
            total_key=total_key,
            total_header=total_header,
            allow_bare_array=allow_bare_array,
            single_object=single_object,
            auto_items=auto_items,
            probed=request_limit > display_limit,
            mapper=mapper,
        )
        remaining = max_rows - rows
        yield from page.items[:remaining]
        rows += len(page.items)
        page_number += 1
        if not page.items or not page.has_more:
            return


async def aiter_pages[T](
    fetch: Callable[[int, int], Awaitable[object]],
    *,
    start_page: int = 1,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_rows: int = DEFAULT_MAX_ROWS,
    items_key: str = "items",
    total_key: str | None = None,
    total_header: str = "x-total-count",
    page_size_cap: int | None = None,
    probe: bool = True,
    allow_bare_array: bool = True,
    single_object: bool = False,
    auto_items: bool = False,
    mapper: ErrorMapper | None = None,
) -> AsyncIterator[T]:
    """Async variant of :func:`iter_pages` for an awaitable ``fetch``."""
    _validate(page_size, max_rows, page_size_cap)
    if isinstance(start_page, bool) or not isinstance(start_page, int) or start_page < 0:
        raise ValueError("start_page must be an integer >= 0")
    page_number = start_page
    rows = 0
    while rows < max_rows:
        display_limit, request_limit = _limits(page_size, max_rows - rows, page_size_cap, probe)
        page = Page.from_response(
            await fetch(page_number, request_limit),
            limit=display_limit,
            offset=rows,
            items_key=items_key,
            total_key=total_key,
            total_header=total_header,
            allow_bare_array=allow_bare_array,
            single_object=single_object,
            auto_items=auto_items,
            probed=request_limit > display_limit,
            mapper=mapper,
        )
        remaining = max_rows - rows
        for item in page.items[:remaining]:
            yield item
        rows += len(page.items)
        page_number += 1
        if not page.items or not page.has_more:
            return


def iter_cursor[T](
    fetch: Callable[[str | None, int], object],
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_rows: int = DEFAULT_MAX_ROWS,
    items_key: str = "items",
    cursor_key: str = "next_cursor",
    cursor_keys: tuple[str, ...] | None = None,
    allow_bare_array: bool = False,
    mapper: ErrorMapper | None = None,
) -> Iterator[T]:
    """Yield rows from a cursor-paginated listing.

    ``fetch(cursor, limit)`` receives ``None`` for the first page and the
    previous ``next_cursor`` thereafter. A missing, empty or repeated cursor
    ends iteration as does an empty page or ``max_rows``.
    """
    _validate(page_size, max_rows, None)
    cursor: str | None = None
    seen: set[str] = set()
    rows = 0
    while rows < max_rows:
        limit = min(page_size, max_rows - rows)
        page = Page.from_cursor(
            fetch(cursor, limit),
            items_key=items_key,
            cursor_key=cursor_key,
            cursor_keys=cursor_keys,
            allow_bare_array=allow_bare_array,
            mapper=mapper,
        )
        remaining = max_rows - rows
        yield from page.items[:remaining]
        rows += len(page.items)
        next_cursor = page.next_cursor
        if not page.items or not next_cursor or next_cursor == cursor or next_cursor in seen:
            return
        if cursor is not None:
            seen.add(cursor)
        cursor = next_cursor


async def aiter_cursor[T](
    fetch: Callable[[str | None, int], Awaitable[object]],
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_rows: int = DEFAULT_MAX_ROWS,
    items_key: str = "items",
    cursor_key: str = "next_cursor",
    cursor_keys: tuple[str, ...] | None = None,
    allow_bare_array: bool = False,
    mapper: ErrorMapper | None = None,
) -> AsyncIterator[T]:
    """Async variant of :func:`iter_cursor` for an awaitable ``fetch``."""
    _validate(page_size, max_rows, None)
    cursor: str | None = None
    seen: set[str] = set()
    rows = 0
    while rows < max_rows:
        limit = min(page_size, max_rows - rows)
        page = Page.from_cursor(
            await fetch(cursor, limit),
            items_key=items_key,
            cursor_key=cursor_key,
            cursor_keys=cursor_keys,
            allow_bare_array=allow_bare_array,
            mapper=mapper,
        )
        remaining = max_rows - rows
        for item in page.items[:remaining]:
            yield item
        rows += len(page.items)
        next_cursor = page.next_cursor
        if not page.items or not next_cursor or next_cursor == cursor or next_cursor in seen:
            return
        if cursor is not None:
            seen.add(cursor)
        cursor = next_cursor


def _validate(page_size: int, max_rows: int, page_size_cap: int | None = None) -> None:
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
        raise ValueError("page_size must be an integer >= 1")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 0:
        raise ValueError("max_rows must be an integer >= 0")
    if page_size_cap is not None and (
        isinstance(page_size_cap, bool) or not isinstance(page_size_cap, int) or page_size_cap < 1
    ):
        raise ValueError("page_size_cap must be an integer >= 1")


def _limits(page_size: int, remaining: int, cap: int | None, probe: bool) -> tuple[int, int]:
    display_limit = min(page_size, remaining)
    if cap is not None:
        display_limit = min(display_limit, cap)
    request_limit = display_limit + 1 if probe else display_limit
    if cap is not None:
        request_limit = min(request_limit, cap)
    return display_limit, request_limit


def _protocol(
    mapper: ErrorMapper | None,
    message: str,
    status: int | None,
    request_id: str | None,
) -> ClientError:
    selected = mapper if mapper is not None else DEFAULT_ERROR_MAPPER
    return selected.protocol(message, status=status, request_id=request_id)


def _unwrap(
    response: object, mapper: ErrorMapper | None
) -> tuple[Any, Mapping[str, str], int | None, str | None]:
    if isinstance(response, RawResponse):
        headers = response.headers
        status = response.status_code
        request_id = response.request_id
        if not response.content:
            raise _protocol(mapper, "API returned an empty list response.", status, request_id)
        try:
            payload = json.loads(response.content)
        except (UnicodeDecodeError, ValueError) as exc:
            raise _protocol(
                mapper,
                "API returned a list response that is not valid JSON.",
                status,
                request_id,
            ) from exc
        return payload, headers, status, request_id
    data = getattr(response, "data", response)
    other_headers = getattr(response, "headers", {})
    other_mapping: Mapping[str, str] = other_headers if isinstance(other_headers, Mapping) else {}
    status_obj = getattr(response, "status", None)
    other_status: int | None = (
        status_obj if isinstance(status_obj, int) and not isinstance(status_obj, bool) else None
    )
    request_id_obj = getattr(response, "request_id", None)
    other_request_id = request_id_obj if isinstance(request_id_obj, str) else None
    return data, other_mapping, other_status, other_request_id


def _as_payload(payload: Any) -> Any:
    if isinstance(payload, BaseModel):
        return payload.model_dump(mode="json")
    return payload


def _extract_items(
    payload: Any,
    *,
    items_key: str,
    total_key: str | None,
    allow_bare_array: bool,
    single_object: bool,
    auto_items: bool,
    status: int | None,
    request_id: str | None,
    mapper: ErrorMapper | None,
) -> tuple[list[Any], int | None]:
    if payload is None:
        return [], None
    if isinstance(payload, (list, tuple)):
        if not allow_bare_array:
            raise _protocol(
                mapper,
                "list response is a bare array but bare arrays are not allowed.",
                status,
                request_id,
            )
        return list(payload), None
    if not isinstance(payload, Mapping):
        raise _protocol(
            mapper,
            "list response is neither an array nor an object.",
            status,
            request_id,
        )
    if items_key in payload:
        raw_items = payload[items_key]
        if not isinstance(raw_items, (list, tuple)):
            raise _protocol(
                mapper,
                f"list response has a non-array {items_key!r}.",
                status,
                request_id,
            )
        items = list(raw_items)
    elif auto_items:
        candidates = [name for name, value in payload.items() if isinstance(value, (list, tuple))]
        if len(candidates) != 1:
            raise _protocol(
                mapper,
                "list response has no unambiguous list field; pass items_key.",
                status,
                request_id,
            )
        items = list(payload[candidates[0]])
    elif single_object:
        return [dict(payload)], None
    else:
        raise _protocol(
            mapper,
            f"list response has no {items_key!r} array.",
            status,
            request_id,
        )
    body_total = _body_total(payload, total_key)
    if body_total is not None and (isinstance(body_total, bool) or not isinstance(body_total, int)):
        raise _protocol(
            mapper,
            "list response has a non-integer total.",
            status,
            request_id,
        )
    return items, body_total


def _body_total(payload: Mapping[str, Any], total_key: str | None) -> Any:
    if total_key is not None:
        return payload.get(total_key)
    for key in ("total_count", "total"):
        if key in payload and payload[key] is not None:
            return payload[key]
    return None


def _total_count(
    headers: Mapping[str, str], body_total: int | None, total_header: str
) -> int | None:
    raw = _header(headers, total_header)
    if raw is not None:
        try:
            header_total = int(raw.strip())
        except ValueError:
            header_total = None
        if header_total is not None and header_total >= 0:
            return header_total
    return body_total


def _header(headers: Mapping[str, str], name: str) -> str | None:
    wanted = name.lower()
    for key, value in headers.items():
        if key.lower() == wanted:
            return value
    return None
