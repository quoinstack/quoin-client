"""Operation metadata and registry validation."""

from __future__ import annotations

from dataclasses import replace

import pytest
from pydantic import BaseModel

from quoin_client.errors import ConfigurationError
from quoin_client.registry import (
    API_VERSIONS,
    IdempotencySupport,
    Operation,
    OperationRegistry,
    PaginationKind,
    ReplaySemantics,
    ResponseKind,
    Scope,
    path_placeholders,
)
from quoin_client.transport import MAX_TIMEOUT_SECONDS


class Item(BaseModel):
    id: str


def make_operation(**overrides: object) -> Operation:
    base = Operation(
        id="items.get",
        method="GET",
        path="/items/{item_id}",
        resource="items",
        required_scope=Scope.READ,
        request_model=None,
        response_model=Item,
        path_params=("item_id",),
    )
    return replace(base, **overrides)  # type: ignore[arg-type]


def test_path_placeholders_order() -> None:
    assert path_placeholders("/a/{x}/b/{y}/{x}") == ("x", "y", "x")
    assert path_placeholders("/a") == ()


def test_operation_normalizes_method_path_params_and_query_params() -> None:
    operation = Operation(
        id="items.create",
        method="post",
        path="/items",
        resource="items",
        required_scope=Scope.WRITE,
        query_params=["a", "b"],
    )
    assert operation.method == "POST"
    assert operation.query_params == ("a", "b")
    assert operation.path_params == ()


def test_registry_lookup_iteration_and_extension() -> None:
    first = make_operation()
    second = make_operation(
        id="items.delete",
        method="DELETE",
        path="/items/{item_id}",
        required_scope=Scope.WRITE,
        path_params=("item_id",),
        response_kind=ResponseKind.NO_CONTENT,
        response_model=None,
    )
    registry = OperationRegistry([first])
    registry.register(second)
    registry.validate()
    assert len(registry) == 2
    assert list(registry) == [first, second]
    assert registry.ids() == ("items.get", "items.delete")
    assert registry.get("items.get") is first
    with pytest.raises(KeyError):
        registry.get("missing")
    assert registry.for_resource("items") == (first, second)
    assert registry.for_resource("other") == ()
    assert "items.get" in registry
    assert "missing" not in registry
    extended = registry.extend([make_operation(id="items.list", path="/items", path_params=())])
    assert len(extended) == 3
    assert registry.api_versions == API_VERSIONS
    assert extended.api_versions == API_VERSIONS
    extended.validate()


def test_registry_custom_api_versions() -> None:
    registry = OperationRegistry(
        [make_operation(api_version="auth")], api_versions=frozenset({"auth"})
    )
    registry.validate()
    assert registry.api_versions == frozenset({"auth"})


def test_valid_optional_features() -> None:
    operation = make_operation(
        method="POST",
        required_scope=Scope.READ,
        scope_reason="read-only search endpoint",
        request_model=Item,
        request_optional=True,
        response_kind=ResponseKind.PAGE,
        pagination=PaginationKind.PAGE,
        idempotency=IdempotencySupport.OPTIONAL,
        replay=ReplaySemantics.HEADER,
        retry_safe=True,
        retry_reason="idempotent server operation",
        timeout_seconds=MAX_TIMEOUT_SECONDS,
        items_field="entries",
        total_field="total",
        page_size_cap=50,
        query_params=("limit", "offset"),
    )
    registry = OperationRegistry([operation])
    registry.validate()


def test_valid_required_idempotency() -> None:
    OperationRegistry(
        [
            make_operation(
                method="POST",
                required_scope=Scope.WRITE,
                idempotency=IdempotencySupport.REQUIRED,
            )
        ]
    ).validate()


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"id": ""}, "operation with an empty id"),
        ({"resource": ""}, "resource must not be empty"),
        ({"path": "items"}, "path must start with '/'"),
        ({"path_params": ("item_id", "item_id")}, "path_params contains duplicates"),
        ({"path_params": ()}, "path placeholder {item_id} is not declared"),
        ({"path_params": ("item_id", "extra")}, "path parameter 'extra' does not appear"),
        ({"query_params": ("a", "a")}, "query_params contains duplicates"),
        ({"method": "CONNECT"}, "unsupported HTTP method"),
        (
            {"required_scope": Scope.WRITE},
            "write scope on safe method GET",
        ),
        (
            {"method": "POST", "required_scope": Scope.READ},
            "read scope on unsafe method POST needs an explicit scope_reason",
        ),
        ({"required_scope": "bogus"}, "unknown required_scope"),
        (
            {"response_kind": ResponseKind.NO_CONTENT, "response_model": Item},
            "no-content response declares a model",
        ),
        (
            {"request_optional": True, "request_model": None},
            "request_optional without a request model",
        ),
        (
            {"response_kind": ResponseKind.PAGE, "response_model": None},
            "page response needs a response model",
        ),
        (
            {"replay": ReplaySemantics.HEADER},
            "replay semantics without idempotency support",
        ),
        ({"api_version": "v9"}, "unknown api_version 'v9'"),
        ({"timeout_seconds": 0}, "timeout_seconds must be a finite positive number"),
        ({"timeout_seconds": float("inf")}, "timeout_seconds must be a finite positive number"),
        ({"timeout_seconds": True}, "timeout_seconds must be a finite positive number"),
        (
            {"timeout_seconds": MAX_TIMEOUT_SECONDS + 1},
            f"timeout_seconds must be <= {MAX_TIMEOUT_SECONDS}",
        ),
        ({"page_size_cap": 0}, "page_size_cap must be an integer >= 1"),
        ({"page_size_cap": True}, "page_size_cap must be an integer >= 1"),
        (
            {"method": "POST", "required_scope": Scope.WRITE, "retry_safe": True},
            "retry_safe write POST needs a retry_reason",
        ),
    ],
)
def test_invalid_operations_are_rejected(overrides: dict[str, object], fragment: str) -> None:
    with pytest.raises(ConfigurationError, match=fragment.replace("{", r"\{").replace("}", r"\}")):
        OperationRegistry([make_operation(**overrides)]).validate()


def test_duplicate_id_and_route_are_rejected() -> None:
    operation = make_operation()
    with pytest.raises(ConfigurationError, match="duplicate operation id"):
        OperationRegistry([operation, operation]).validate()
    same_route = make_operation(id="items.other")
    with pytest.raises(ConfigurationError, match="duplicate route GET /items/\\{item_id\\}"):
        OperationRegistry([operation, same_route]).validate()


def test_invalid_scope_reason_blank_is_rejected() -> None:
    operation = make_operation(method="POST", required_scope=Scope.READ, scope_reason="   ")
    with pytest.raises(ConfigurationError, match="needs an explicit scope_reason"):
        OperationRegistry([operation]).validate()
