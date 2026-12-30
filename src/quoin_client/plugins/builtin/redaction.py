"""Secret redaction for error details, messages and telemetry payloads.

Configured secret values are removed verbatim (longest first), then credential
headers, URL userinfo, bearer tokens and token-shaped values are replaced with
``[REDACTED]``. The plugin never replaces the typed error itself: it attaches
redacted copies as details and records a redacted copy of the message that
the executor applies before raising.
"""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import SecretStr

from ...redaction import REDACTED, Redactor
from ..base import ErrorContext, Plugin, PluginSlot

__all__ = ["REDACTED", "RedactionPlugin"]


class RedactionPlugin(Plugin):
    """Scrub secrets from the strings plugins attach to a failure."""

    id = "redaction"
    slot = PluginSlot.OBSERVABILITY

    def __init__(self, secrets: Iterable[str | SecretStr] = ()) -> None:
        self._redactor = Redactor(secrets)

    @property
    def redactor(self) -> Redactor:
        """This plugin's configured redactor, so executors can merge it."""
        return self._redactor

    def merged_with(self, other: RedactionPlugin) -> RedactionPlugin:
        """A plugin that scrubs the secrets of both this and ``other``."""
        combined = RedactionPlugin()
        combined._redactor = self._redactor.merged_with(other._redactor)
        return combined

    def redact(self, text: str) -> str:
        """Return ``text`` with configured secrets and token-like values removed."""
        return self._redactor.redact(text)

    def on_error(self, ctx: ErrorContext) -> None:
        for name, value in ctx.details.items():
            ctx.add_detail(name, self.redact(value))
        message = ctx.error.message
        redacted = self.redact(message)
        ctx.add_detail("error_message", redacted)
        ctx.set_redacted_message(redacted)
