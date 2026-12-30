"""Idempotency-key injection for operations that accept it.

The key is forwarded only when the operation metadata accepts or requires one.
An operation that cannot accept a key rejects one instead of silently dropping
it, and an operation that requires a key fails closed when it is missing.
"""

from __future__ import annotations

from ...errors import ConfigurationError
from ..base import Plugin, PluginSlot, RequestContext

__all__ = ["IdempotencyPlugin"]

_MAX_KEY_LENGTH = 255


class IdempotencyPlugin(Plugin):
    """Inject ``Idempotency-Key`` when supplied and enforce required keys."""

    id = "idempotency"
    slot = PluginSlot.IDEMPOTENCY

    def before_request(self, ctx: RequestContext) -> None:
        key = ctx.idempotency_key
        idempotency = str(ctx.operation.idempotency)
        if key is not None:
            if not isinstance(key, str) or not 1 <= len(key) <= _MAX_KEY_LENGTH:
                raise ConfigurationError(
                    f"Idempotency-Key must be a string of 1-{_MAX_KEY_LENGTH} characters"
                )
            if idempotency == "none":
                raise ConfigurationError(
                    f"operation {ctx.operation.id!r} does not accept an Idempotency-Key"
                )
            ctx.headers.set("Idempotency-Key", key)
            return
        if idempotency == "required":
            raise ConfigurationError(f"operation {ctx.operation.id!r} requires an Idempotency-Key")
