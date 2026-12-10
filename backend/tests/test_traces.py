"""Trace format contract: one JSON line per event."""

import io
import logging
from datetime import UTC, datetime

import pytest
from llm_doubles import lines
from opentelemetry.sdk.trace import TracerProvider

from jazzbot import traces


def test_one_json_line_with_envelope_then_flat_fields(stream: io.StringIO) -> None:
    traces.emit("llm.call", model="m", tokens_in=3)

    [line] = lines(stream)
    assert list(line) == [
        "ts",
        "level",
        "event",
        "conversation_id",
        "run_id",
        "step",
        "model",
        "tokens_in",
    ]
    assert line["level"] == "INFO"
    assert line["event"] == "llm.call"
    assert line["model"] == "m"
    assert line["tokens_in"] == 3
    # Outside a run, the ids and the step are null.
    assert line["conversation_id"] is None
    assert line["run_id"] is None
    assert line["step"] is None


def test_run_id_and_step_come_from_contextvars(stream: io.StringIO) -> None:
    run_token = traces.run_id.set("run-1")
    step_token = traces.step.set(2)
    try:
        traces.emit("llm.call")
    finally:
        traces.run_id.reset(run_token)
        traces.step.reset(step_token)

    [line] = lines(stream)
    assert line["run_id"] == "run-1"
    assert line["step"] == 2


def test_ts_is_iso_8601_utc(stream: io.StringIO) -> None:
    traces.emit("llm.call")

    [line] = lines(stream)
    assert datetime.fromisoformat(line["ts"]).utcoffset() == UTC.utcoffset(None)


def test_level_is_passed_through(stream: io.StringIO) -> None:
    traces.emit("llm.call", logging.WARNING)

    [line] = lines(stream)
    assert line["level"] == "WARNING"


def test_trace_id_only_while_a_span_is_active(stream: io.StringIO) -> None:
    # A local provider: the global one stays untouched, as in the app.
    provider = TracerProvider()
    traces.emit("llm.call")  # no span: no trace_id key, the line is unchanged
    with provider.get_tracer("test").start_as_current_span("span") as span:
        traces.emit("llm.call")
    provider.shutdown()

    outside, inside = lines(stream)
    assert "trace_id" not in outside
    assert list(inside)[:7] == [
        "ts",
        "level",
        "event",
        "conversation_id",
        "run_id",
        "step",
        "trace_id",
    ]
    assert inside["trace_id"] == format(span.get_span_context().trace_id, "032x")


def test_configure_twice_does_not_duplicate_lines(stream: io.StringIO) -> None:
    # configure() runs once at startup, but tests call it repeatedly: it must
    # replace its handler, not stack a second one.
    traces.configure(stream)

    traces.emit("llm.call")

    assert len(lines(stream)) == 1


@pytest.mark.parametrize("name", ["ts", "level", "event", "run_id", "step", "trace_id"])
def test_field_reusing_an_envelope_name_is_rejected(name: str) -> None:
    # A field must never silently overwrite the envelope (a wrong run_id would
    # attach the event to another run).
    with pytest.raises(ValueError, match=name):
        traces.emit("llm.call", **{name: "x"})
