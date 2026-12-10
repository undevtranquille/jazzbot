"""Unified trace format: one JSON line per event on stdout."""

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, TextIO

from opentelemetry import trace

# Contextvars, not arguments: each asyncio task sees its own conversation, run and step.
conversation_id: ContextVar[str | None] = ContextVar("conversation_id", default=None)
run_id: ContextVar[str | None] = ContextVar("run_id", default=None)
step: ContextVar[int | None] = ContextVar("step", default=None)

# conversation_id is left out: an event may name another conversation (an eviction).
_ENVELOPE = ("ts", "level", "event", "run_id", "step", "trace_id")

_logger = logging.getLogger("jazzbot.trace")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        envelope = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
            # Read in emit(), in the caller's context, and carried by the record.
            "conversation_id": getattr(record, "conversation_id", None),
            "run_id": getattr(record, "run_id", None),
            "step": getattr(record, "step", None),
        }
        fields: dict[str, Any] = getattr(record, "fields", {})
        # default=str: a non-JSON value degrades to text instead of losing the event.
        return json.dumps(envelope | fields, default=str)


def configure(stream: TextIO | None = None) -> None:
    """Send traces to `stream` (stdout by default). Called once at startup."""
    handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
    handler.setFormatter(JsonFormatter())
    # Replace, never add: a second call must not duplicate every line.
    _logger.handlers = [handler]
    _logger.setLevel(logging.INFO)
    # Not passed to the root logger: its handlers would print the line again.
    _logger.propagate = False


def emit(event: str, level: int = logging.INFO, /, **fields: Any) -> None:
    """Emit one event: the envelope, then `fields`, flat."""
    # event and level are positional-only, so a field named "level" lands in
    # `fields` and is rejected below instead of silently becoming the level.
    if clash := fields.keys() & _ENVELOPE:
        raise ValueError(f"fields reuse envelope names: {sorted(clash)}")
    # Links the line to its Phoenix trace; first of the fields, so right after the
    # envelope. No active span (tracing off): no key.
    span_context = trace.get_current_span().get_span_context()
    if span_context.is_valid:
        fields = {"trace_id": trace.format_trace_id(span_context.trace_id), **fields}
    _logger.log(
        level,
        event,
        extra={
            "conversation_id": conversation_id.get(),
            "run_id": run_id.get(),
            "step": step.get(),
            "fields": fields,
        },
    )
