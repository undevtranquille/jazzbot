"""OpenTelemetry spans of the agent, for Phoenix. Off unless an endpoint is configured.

The JSON lines of traces.py stay the source of truth: spans only mirror them.
"""

import logging
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Any

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.semconv.resource import ResourceAttributes
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import NoOpTracer, Span, Status, StatusCode, Tracer

from jazzbot import traces
from jazzbot.config import Settings

# Seconds per export, retries included: bounds the wait on a stopped collector.
EXPORT_TIMEOUT = 2.0
TRACER_NAME = "jazzbot"

_tracer: Tracer = NoOpTracer()


def tracer() -> Tracer:
    """The agent's tracer: a no-op until start(), so spans cost nothing when off."""
    return _tracer


def span(name: str, kind: OpenInferenceSpanKindValues) -> AbstractContextManager[Span]:
    """A child of the current span. The caller sets the status: no record_exception,
    since an exception's text may hold the user's words."""
    return tracer().start_as_current_span(
        name,
        attributes={SpanAttributes.OPENINFERENCE_SPAN_KIND: kind.value},
        record_exception=False,
        set_status_on_exception=False,
    )


@contextmanager
def traced(
    event: str, kind: OpenInferenceSpanKindValues, fields: dict[str, Any]
) -> Iterator[Span]:
    """Run the block in a span, then log `event` with `fields` as they are then. The
    line and the span's status name the error's type only."""
    error: str | None = None
    with span(event, kind) as current:
        try:
            yield current
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            # Inside the span: the line carries its trace_id.
            level = logging.ERROR if error else logging.INFO
            traces.emit(event, level, **fields, error_type=error)
            current.set_status(StatusCode.ERROR if error else StatusCode.OK, error)


def start(
    exporter: SpanExporter, *, project: str, log_content: bool, batch: bool = True
) -> TracerProvider:
    """Send the agent's spans and the instrumented LLM calls to `exporter`; batch
    exports off the request path, batch=False exports at once (tests)."""
    global _tracer
    # Resource(), not Resource.create(): no OTEL_* variable may change the config.
    provider = TracerProvider(
        resource=Resource({ResourceAttributes.PROJECT_NAME: project})
    )
    if not log_content:
        exporter = _Redacting(exporter)
    processor = BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter)
    provider.add_span_processor(processor)
    # Passed, never set globally: a global provider can be set only once per process.
    # hide_*: no message text, tool argument or reply in the LLM span (GDPR, as logs).
    OpenAIInstrumentor().instrument(
        tracer_provider=provider,
        config=TraceConfig(hide_inputs=not log_content, hide_outputs=not log_content),
    )
    _tracer = provider.get_tracer(TRACER_NAME)
    return provider


def from_settings(settings: Settings, *, log_content: bool) -> TracerProvider | None:
    """Start tracing if an endpoint is configured; None (and no network) otherwise."""
    if settings.otlp_traces_endpoint is None:
        return None
    exporter = OTLPSpanExporter(
        endpoint=str(settings.otlp_traces_endpoint), timeout=EXPORT_TIMEOUT
    )
    return start(exporter, project=settings.trace_project, log_content=log_content)


def stop(provider: TracerProvider | None) -> None:
    """Flush what is pending, then stop; bounded by EXPORT_TIMEOUT. No-op when off."""
    global _tracer
    if provider is None:
        return
    OpenAIInstrumentor().uninstrument()
    _tracer = NoOpTracer()
    provider.force_flush(int(EXPORT_TIMEOUT * 1000))
    provider.shutdown()


class _Redacting(SpanExporter):
    """Keeps only the exception type in the instrumentation's events and status.

    The OpenAI instrumentation records the exception and writes "Type: message" in
    the status; TraceConfig masks neither, and the message can echo user text (a
    provider's error body). Our spans pass unchanged: their status is a type or a
    tool's error_message, already free of user text.
    """

    def __init__(self, exporter: SpanExporter) -> None:
        self._exporter = exporter

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._exporter.export([_redact(span) for span in spans])

    def shutdown(self) -> None:
        self._exporter.shutdown()


def _redact(span: ReadableSpan) -> ReadableSpan:
    scope = span.instrumentation_scope
    if scope is not None and scope.name == TRACER_NAME:
        return span
    # ReadableSpan's constructor is not a stable API: a test guards this copy.
    description = span.status.description
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=span.attributes,
        events=[
            Event(
                event.name,
                {
                    key: value
                    for key, value in (event.attributes or {}).items()
                    if key == "exception.type"
                },
                event.timestamp,
            )
            for event in span.events
        ],
        links=span.links,
        kind=span.kind,
        status=Status(
            span.status.status_code,
            description.partition(":")[0] if description else None,
        ),
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )
