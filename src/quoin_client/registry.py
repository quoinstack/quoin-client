"""Declarative operation registry: metadata, lookup and validation.

An :class:`Operation` describes one API endpoint as data: method, path,
resource, required token scope, wire models and the capabilities (response
kind, pagination, idempotency, retry safety, timeout) the executor reads.
Nothing in the executor branches on an operation id; behaviour comes from this
metadata. Concrete operation tables, models and resources stay in the owning
application repository.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from .errors import ConfigurationError
from .transport import MAX_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from pydantic import BaseModel

__all__ = [
    "API_VERSIONS",
    "SAFE_METHODS",
    "IdempotencySupport",
    "Operation",
    "OperationRegistry",
    "PaginationKind",
    "ReplaySemantics",
    "ResponseKind",
    "Scope",
    "path_placeholders",
]

#: Default API path majors this registry knows how to speak.
API_VERSIONS: frozenset[str] = frozenset({"v1"})

#: Methods that are safe to repeat without any extra contract.
SAFE_METHODS: frozenset[str] = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})

_SUPPORTED_METHODS: frozenset[str] = frozenset(
    {"GET", "HEAD", "OPTIONS", "TRACE", "POST", "PUT", "PATCH", "DELETE"}
)

_PLACEHOLDER_RE = re.compile(r"\{([^{}]+)\}")


class Scope(StrEnum):
    """The token scope an operation needs."""

    READ = "read"
    WRITE = "write"


class IdempotencySupport(StrEnum):
    """Whether an operation accepts an ``Idempotency-Key`` header."""

    NONE = "none"
    OPTIONAL = "optional"
    REQUIRED = "required"


class ReplaySemantics(StrEnum):
    """How a replayed idempotent response is signalled."""

    NONE = "none"
    HEADER = "header"  # ``Idempotency-Replayed: true``


class ResponseKind(StrEnum):
    """How the executor interprets a successful response body."""

    MODEL = "model"  # JSON value validated against response_model (or free-form)
    PAGE = "page"  # object envelope validated against response_model
    ARRAY = "array"  # JSON array whose items are validated against response_model
    NO_CONTENT = "no_content"  # 204/205 with no body


class PaginationKind(StrEnum):
    """How a list operation is paginated."""

    NONE = "none"
    LIMIT_OFFSET = "limit_offset"
    PAGE = "page"
    CURSOR = "cursor"


def path_placeholders(path: str) -> tuple[str, ...]:
    """The ``{placeholder}`` names in ``path``, in order of appearance."""
    return tuple(_PLACEHOLDER_RE.findall(path))


def _normalize_enum(value: object, enum_type: type[Any]) -> object:
    if isinstance(value, enum_type):
        return value
    if isinstance(value, str):
        try:
            return enum_type(value)
        except ValueError:
            return value
    return value


@dataclass(frozen=True, slots=True)
class Operation:
    """One API endpoint as declarative metadata."""

    id: str
    method: str
    path: str
    resource: str
    required_scope: Scope
    request_model: type[BaseModel] | None = None
    response_model: Any | None = None
    response_kind: ResponseKind = ResponseKind.MODEL
    pagination: PaginationKind = PaginationKind.NONE
    idempotency: IdempotencySupport = IdempotencySupport.NONE
    replay: ReplaySemantics = ReplaySemantics.NONE
    retry_safe: bool = False
    retry_reason: str = ""
    timeout_seconds: float | None = None
    api_version: str = "v1"
    deprecated: bool = False
    summary: str = ""
    path_params: tuple[str, ...] = ()
    query_params: tuple[str, ...] = ()
    request_optional: bool = False
    scope_reason: str = ""
    items_field: str | None = None
    total_field: str | None = None
    page_size_cap: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", self.method.upper())
        object.__setattr__(self, "path_params", tuple(self.path_params))
        object.__setattr__(self, "query_params", tuple(self.query_params))
        object.__setattr__(self, "required_scope", _normalize_enum(self.required_scope, Scope))
        object.__setattr__(self, "response_kind", _normalize_enum(self.response_kind, ResponseKind))
        object.__setattr__(
            self, "idempotency", _normalize_enum(self.idempotency, IdempotencySupport)
        )
        object.__setattr__(self, "replay", _normalize_enum(self.replay, ReplaySemantics))
        object.__setattr__(self, "pagination", _normalize_enum(self.pagination, PaginationKind))


class OperationRegistry:
    """An ordered collection of operations with lookup and validation."""

    def __init__(
        self,
        operations: Iterable[Operation] = (),
        *,
        api_versions: Iterable[str] = API_VERSIONS,
    ) -> None:
        self._operations: list[Operation] = list(operations)
        self._api_versions: frozenset[str] = frozenset(api_versions)

    @property
    def api_versions(self) -> frozenset[str]:
        """The API path majors this registry accepts."""
        return self._api_versions

    def register(self, operation: Operation) -> None:
        """Append one operation (validation is a separate, explicit step)."""
        self._operations.append(operation)

    def extend(self, operations: Iterable[Operation]) -> OperationRegistry:
        """Return a new registry with ``operations`` appended."""
        return OperationRegistry((*self._operations, *operations), api_versions=self._api_versions)

    def get(self, operation_id: str) -> Operation:
        """Return the operation with ``operation_id`` or raise ``KeyError``."""
        for operation in self._operations:
            if operation.id == operation_id:
                return operation
        raise KeyError(f"unknown operation id: {operation_id!r}")

    def for_resource(self, resource: str) -> tuple[Operation, ...]:
        """Every operation belonging to ``resource``, in registration order."""
        return tuple(op for op in self._operations if op.resource == resource)

    def ids(self) -> tuple[str, ...]:
        """Every registered operation id, in registration order."""
        return tuple(op.id for op in self._operations)

    def validate(self) -> None:
        """Raise :class:`ConfigurationError` if the table is incoherent."""
        problems: list[str] = []
        seen_ids: set[str] = set()
        seen_routes: set[tuple[str, str]] = set()
        for operation in self._operations:
            label = operation.id or "<empty id>"
            if not operation.id:
                problems.append("operation with an empty id")
            if operation.id in seen_ids:
                problems.append(f"duplicate operation id {operation.id!r}")
            seen_ids.add(operation.id)

            route = (operation.method, operation.path)
            if route in seen_routes:
                problems.append(f"duplicate route {operation.method} {operation.path}")
            seen_routes.add(route)

            if not operation.resource:
                problems.append(f"{label}: resource must not be empty")
            if not operation.path.startswith("/"):
                problems.append(f"{label}: path must start with '/', got {operation.path!r}")
            placeholders = path_placeholders(operation.path)
            declared = tuple(operation.path_params)
            if len(set(declared)) != len(declared):
                problems.append(f"{label}: path_params contains duplicates")
            for name in placeholders:
                if name not in declared:
                    problems.append(
                        f"{label}: path placeholder {{{name}}} is not declared in path_params"
                    )
            for name in declared:
                if name not in placeholders:
                    problems.append(f"{label}: path parameter {name!r} does not appear in the path")
            if len(set(operation.query_params)) != len(operation.query_params):
                problems.append(f"{label}: query_params contains duplicates")

            if operation.method not in _SUPPORTED_METHODS:
                problems.append(f"{label}: unsupported HTTP method {operation.method!r}")
            scope = operation.required_scope
            if not isinstance(scope, Scope):
                problems.append(f"{label}: unknown required_scope {scope!r}")
            else:
                if scope is Scope.WRITE and operation.method in SAFE_METHODS:
                    problems.append(f"{label}: write scope on safe method {operation.method}")
                if scope is Scope.READ and operation.method not in SAFE_METHODS:
                    if not operation.scope_reason.strip():
                        problems.append(
                            f"{label}: read scope on unsafe method {operation.method}"
                            " needs an explicit scope_reason"
                        )

            response_kind = operation.response_kind
            if not isinstance(response_kind, ResponseKind):
                problems.append(f"{label}: unknown response_kind {response_kind!r}")
            else:
                if response_kind is ResponseKind.NO_CONTENT:
                    if operation.response_model is not None:
                        problems.append(f"{label}: no-content response declares a model")
                if response_kind is ResponseKind.PAGE and operation.response_model is None:
                    problems.append(f"{label}: page response needs a response model")
            idempotency = operation.idempotency
            if not isinstance(idempotency, IdempotencySupport):
                problems.append(f"{label}: unknown idempotency {idempotency!r}")
            replay = operation.replay
            if not isinstance(replay, ReplaySemantics):
                problems.append(f"{label}: unknown replay {replay!r}")
            if not isinstance(operation.pagination, PaginationKind):
                problems.append(f"{label}: unknown pagination {operation.pagination!r}")

            if operation.request_optional and operation.request_model is None:
                problems.append(f"{label}: request_optional without a request model")

            if (
                isinstance(replay, ReplaySemantics)
                and isinstance(idempotency, IdempotencySupport)
                and replay is not ReplaySemantics.NONE
                and idempotency is IdempotencySupport.NONE
            ):
                problems.append(f"{label}: replay semantics without idempotency support")

            if operation.api_version not in self._api_versions:
                problems.append(f"{label}: unknown api_version {operation.api_version!r}")

            if operation.timeout_seconds is not None:
                timeout = operation.timeout_seconds
                if (
                    isinstance(timeout, bool)
                    or not isinstance(timeout, (int, float))
                    or not math.isfinite(timeout)
                    or timeout <= 0
                ):
                    problems.append(f"{label}: timeout_seconds must be a finite positive number")
                elif timeout > MAX_TIMEOUT_SECONDS:
                    problems.append(
                        f"{label}: timeout_seconds must be <= {MAX_TIMEOUT_SECONDS},"
                        f" got {timeout!r}"
                    )

            if operation.page_size_cap is not None:
                cap = operation.page_size_cap
                if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
                    problems.append(f"{label}: page_size_cap must be an integer >= 1")

            if operation.retry_safe and operation.method in {"POST", "PATCH"}:
                problems.append(f"{label}: retry_safe is not allowed on {operation.method}")
            elif (
                operation.retry_safe
                and operation.method not in SAFE_METHODS
                and not operation.retry_reason.strip()
            ):
                problems.append(
                    f"{label}: retry_safe write {operation.method} needs a retry_reason"
                )

        if problems:
            raise ConfigurationError("invalid operation registry: " + "; ".join(problems))

    def __iter__(self) -> Iterator[Operation]:
        return iter(self._operations)

    def __len__(self) -> int:
        return len(self._operations)

    def __contains__(self, operation_id: object) -> bool:
        return any(op.id == operation_id for op in self._operations)
