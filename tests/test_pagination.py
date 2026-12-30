"""Pagination normalization and capped offset/page/cursor iteration."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from quoin_client.errors import ClientError, ErrorMapper, ProtocolError
from quoin_client.pagination import (
    Page,
    aiter_all,
    aiter_cursor,
    aiter_pages,
    iter_all,
    iter_cursor,
    iter_pages,
)
from quoin_client.testing import make_response


class Item(BaseModel):
    id: str


class Envelope(BaseModel):
    items: list[Item]
    total: int = 0


def _result(data: object, headers: dict[str, str] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        data=data,
        headers=headers or {},
        status=200,
        request_id="req-1",
    )


def test_page_from_response_reads_envelopes_and_totals() -> None:
    page = Page.from_response(
        make_response(
            200,
            {"items": [1, 2, 3], "total_count": 5},
            headers={"X-Total-Count": "9"},
        ),
        limit=2,
        offset=0,
    )
    assert page.items == (1, 2)
    assert page.total_count == 9
    assert page.has_more is True
    assert page.offset == 0
    assert page.limit == 2
    assert page.next_offset == 2
    assert page.request_id is None

    fallback = Page.from_response(make_response(200, {"items": [1], "total": 4}))
    assert fallback.total_count == 4
    assert fallback.has_more is True
    # Invalid header total falls back to the body total.
    header_bad = Page.from_response(
        make_response(200, {"items": [1], "total": 2}, headers={"x-total-count": "nope"})
    )
    assert header_bad.total_count == 2
    # Negative header total is ignored too.
    negative_header = Page.from_response(
        make_response(200, {"items": [1]}, headers={"x-total-count": "-1"})
    )
    assert negative_header.total_count is None


def test_page_from_response_bare_arrays_single_object_and_auto_items() -> None:
    assert Page.from_response([1, 2]).items == (1, 2)
    with pytest.raises(ProtocolError, match="bare array"):
        Page.from_response([1, 2], allow_bare_array=False)
    single = Page.from_response({"id": 1}, single_object=True)
    assert single.items == ({"id": 1},)
    assert single.has_more is False
    auto = Page.from_response({"entries": [1, 2], "total": 2}, items_key="entries", auto_items=True)
    assert auto.items == (1, 2)
    assert auto.total_count == 2
    auto_fallback = Page.from_response({"logs": [1], "other": "x"}, auto_items=True)
    assert auto_fallback.items == (1,)
    with pytest.raises(ProtocolError, match="no unambiguous list field"):
        Page.from_response({"a": [1], "b": [2]}, auto_items=True)
    with pytest.raises(ProtocolError, match="no unambiguous list field"):
        Page.from_response({"a": 1}, auto_items=True)
    with pytest.raises(ProtocolError, match="has no 'items' array"):
        Page.from_response({"other": [1]})


def test_page_from_response_custom_total_key_and_pydantic_models() -> None:
    page = Page.from_response(
        make_response(200, {"items": [1], "count": 4}),
        total_key="count",
        total_header="x-none",
    )
    assert page.total_count == 4
    model_page = Page.from_response(_result(Envelope(items=[Item(id="a")], total=1)))
    assert model_page.items == (Envelope(items=[Item(id="a")], total=1).items[0].model_dump(),)
    assert model_page.total_count == 1
    assert Page.from_response(_result(None)).items == ()


def test_page_from_response_validation_errors() -> None:
    with pytest.raises(ProtocolError, match="empty list response"):
        Page.from_response(make_response(200, content=b""))
    with pytest.raises(ProtocolError, match="not valid JSON"):
        Page.from_response(make_response(200, content=b"not-json"))
    with pytest.raises(ProtocolError, match="non-integer total"):
        Page.from_response({"items": [], "total": True})
    with pytest.raises(ProtocolError, match="non-integer total"):
        Page.from_response({"items": [], "count": "bad"}, total_key="count")
    with pytest.raises(ProtocolError, match="non-array 'items'"):
        Page.from_response({"items": "bad"})
    with pytest.raises(ProtocolError, match="neither an array nor an object"):
        Page.from_response(3)


def test_page_from_response_with_mapper_and_protocol_fallback() -> None:
    class AppClientError(ClientError):
        pass

    mapper = ErrorMapper(base=AppClientError)
    with pytest.raises(AppClientError) as caught:
        Page.from_response(make_response(200, content=b"nope"), mapper=mapper)
    assert isinstance(caught.value, ProtocolError)


def test_probed_false_uses_full_page_heuristic_and_total() -> None:
    full_no_total = Page.from_response([1, 2], limit=2, probed=False)
    assert full_no_total.has_more is True
    short = Page.from_response([1], limit=2, probed=False)
    assert short.has_more is False
    with_total = Page.from_response({"items": [1, 2], "total": 4}, limit=2, offset=0, probed=False)
    assert with_total.has_more is True
    ended = Page.from_response({"items": [1, 2], "total": 2}, limit=2, probed=False)
    assert ended.has_more is False
    no_limit = Page.from_response({"items": [1], "total": 1})
    assert no_limit.has_more is False
    no_limit_more = Page.from_response({"items": [1], "total": 3})
    assert no_limit_more.has_more is True


def test_iter_all_walks_probed_pages_with_cap_and_max_rows() -> None:
    pages = {
        0: [1, 2],
        2: [3, 4],
        4: [5],
    }
    calls: list[tuple[int, int]] = []

    def fetch(offset: int, request_limit: int) -> object:
        calls.append((offset, request_limit))
        remaining = pages.get(offset, [])
        return {"items": remaining[:request_limit], "total": 5}

    assert list(iter_all(fetch, page_size=2)) == [1, 2, 3, 4, 5]
    assert calls == [(0, 3), (2, 3), (4, 3)]


def test_iter_all_without_total_uses_probe_and_stops_on_empty() -> None:
    data = [1, 2, 3]

    def fetch(offset: int, request_limit: int) -> object:
        return {"items": data[offset : offset + request_limit]}

    assert list(iter_all(fetch, page_size=2)) == [1, 2, 3]
    assert list(iter_all(lambda offset, limit: {"items": []}, page_size=2)) == []
    calls: list[tuple[int, int]] = []

    def fetch_capped(offset: int, request_limit: int) -> object:
        calls.append((offset, request_limit))
        items = list(range(offset, offset + request_limit))
        return {"items": items, "total": 1000}

    assert list(iter_all(fetch_capped, page_size=5, page_size_cap=2, max_rows=5)) == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert all(request_limit <= 2 for _, request_limit in calls)


def test_iter_all_probe_false_and_max_rows_zero_and_validation() -> None:
    calls: list[tuple[int, int]] = []

    def fetch(offset: int, request_limit: int) -> object:
        calls.append((offset, request_limit))
        if offset == 0:
            return [1, 2]
        if offset == 2:
            return [3]
        return []

    assert list(iter_all(fetch, page_size=2, probe=False)) == [1, 2, 3]
    assert calls == [(0, 2), (2, 2)]
    assert list(iter_all(lambda offset, limit: [], max_rows=0)) == []
    for kwargs in (
        {"page_size": 0},
        {"page_size": True},
        {"max_rows": -1},
        {"max_rows": True},
        {"page_size_cap": 0},
        {"page_size_cap": True},
    ):
        with pytest.raises(ValueError):
            list(iter_all(lambda offset, limit: [], **kwargs))  # type: ignore[arg-type]


def test_iter_pages_walks_page_numbers_and_caps() -> None:
    pages = {
        0: {"items": [1, 2], "total": 4},
        1: {"items": [3, 4], "total": 4},
        2: {"items": [], "total": 4},
    }
    seen: list[tuple[int, int]] = []

    def fetch(page: int, limit: int) -> object:
        seen.append((page, limit))
        return pages[page]

    assert list(iter_pages(fetch, start_page=0, page_size=2)) == [1, 2, 3, 4]
    assert seen == [(0, 3), (1, 3)]
    assert list(
        iter_pages(
            lambda page, limit: {"items": list(range(page, page + limit))},
            page_size=1,
            max_rows=3,
        )
    ) == [1, 2, 3]
    with pytest.raises(ValueError):
        list(iter_pages(lambda page, limit: [], start_page=-1))
    with pytest.raises(ValueError):
        list(iter_pages(lambda page, limit: [], start_page=True))


async def test_async_iterators_mirror_sync() -> None:
    async def fetch_all(offset: int, limit: int) -> object:
        if offset == 0:
            return {"items": [1, 2][:limit], "total": 3}
        if offset == 2:
            return {"items": [3][:limit], "total": 3}
        return {"items": []}

    assert [item async for item in aiter_all(fetch_all, page_size=2)] == [1, 2, 3]

    async def fetch_pages(page: int, limit: int) -> object:
        return {1: {"items": [1, 2], "total": 3}, 2: {"items": [3], "total": 3}}[page]

    assert [item async for item in aiter_pages(fetch_pages, page_size=2)] == [1, 2, 3]
    assert [item async for item in aiter_all(fetch_all, max_rows=0)] == []
    assert [item async for item in aiter_pages(fetch_pages, max_rows=0)] == []
    with pytest.raises(ValueError):
        [item async for item in aiter_pages(fetch_pages, start_page=-1)]


def test_page_from_cursor_shapes() -> None:
    page = Page.from_cursor({"items": [1, 2], "next_cursor": "abc"})
    assert page.items == (1, 2)
    assert page.next_cursor == "abc"
    fallback = Page.from_cursor({"items": [1], "next": "xyz"}, cursor_keys=("next_cursor", "next"))
    assert fallback.next_cursor == "xyz"
    none_cursor = Page.from_cursor({"items": [1], "next_cursor": None})
    assert none_cursor.next_cursor is None
    empty_cursor = Page.from_cursor({"items": [1], "next_cursor": ""})
    assert empty_cursor.next_cursor is None
    bare = Page.from_cursor([1, 2], allow_bare_array=True)
    assert bare.items == (1, 2)
    assert bare.next_cursor is None
    with pytest.raises(ProtocolError, match="expected an object envelope"):
        Page.from_cursor([1, 2])
    with pytest.raises(ProtocolError, match="not an object envelope"):
        Page.from_cursor(3)
    with pytest.raises(ProtocolError, match="no 'items' array"):
        Page.from_cursor({"next_cursor": "x"})
    with pytest.raises(ProtocolError, match="non-string 'next_cursor'"):
        Page.from_cursor({"items": [], "next_cursor": 3})


def test_iter_cursor_walks_until_null_and_stops_on_repeat() -> None:
    pages = {
        None: {"items": [1, 2], "next_cursor": "a"},
        "a": {"items": [3], "next_cursor": "b"},
        "b": {"items": [4], "next_cursor": None},
    }
    calls: list[tuple[str | None, int]] = []

    def fetch(cursor: str | None, limit: int) -> object:
        calls.append((cursor, limit))
        return pages[cursor]

    assert list(iter_cursor(fetch, page_size=2)) == [1, 2, 3, 4]
    assert calls == [(None, 2), ("a", 2), ("b", 2)]

    repeated = iter(
        [
            {"items": [1], "next_cursor": "a"},
            {"items": [2], "next_cursor": "a"},
            {"items": [3], "next_cursor": "b"},
        ]
    )
    assert list(iter_cursor(lambda cursor, limit: next(repeated), page_size=1)) == [1, 2]

    cycle = iter(
        [
            {"items": [1], "next_cursor": "a"},
            {"items": [2], "next_cursor": "b"},
            {"items": [3], "next_cursor": "a"},
        ]
    )
    assert list(iter_cursor(lambda cursor, limit: next(cycle), page_size=1)) == [1, 2, 3]

    empty_items = iter(
        [
            {"items": [], "next_cursor": "a"},
            {"items": [1], "next_cursor": "b"},
        ]
    )
    assert list(iter_cursor(lambda cursor, limit: next(empty_items), page_size=1)) == []

    assert list(iter_cursor(lambda cursor, limit: {"items": [1]}, page_size=1, max_rows=1)) == [1]
    assert list(iter_cursor(lambda cursor, limit: [1], allow_bare_array=True)) == [1]
    with pytest.raises(ValueError):
        list(iter_cursor(lambda cursor, limit: {}, page_size=0))


async def test_aiter_cursor_mirrors_iter_cursor() -> None:
    async def fetch(cursor: str | None, limit: int) -> object:
        if cursor is None:
            return {"items": [1, 2], "next_cursor": "a"}
        if cursor == "a":
            return {"items": [3], "next_cursor": None}
        raise AssertionError("unexpected cursor")

    assert [item async for item in aiter_cursor(fetch, page_size=2)] == [1, 2, 3]
    assert [
        item
        async for item in aiter_cursor(
            lambda cursor, limit: _async_value({"items": [1], "next_cursor": None})
        )
    ] == [1]
    assert [item async for item in aiter_cursor(fetch, max_rows=0)] == []

    async def fetch_cycle(cursor: str | None, limit: int) -> object:
        if cursor is None:
            return {"items": [1], "next_cursor": "a"}
        if cursor == "a":
            return {"items": [2], "next_cursor": "b"}
        return {"items": [3], "next_cursor": "a"}

    assert [item async for item in aiter_cursor(fetch_cycle, page_size=1)] == [1, 2, 3]


async def _async_value(value: object) -> object:
    return value
