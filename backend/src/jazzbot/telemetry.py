"""OpenTelemetry spans of the agent, for Phoenix. Off unless an endpoint is configured.

The JSON lines of traces.py stay the source of truth: spans only mirror them.
"""

from collections.abc import Sequence

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.semconv.resource import ResourceAttributes
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import NoOpTracer, Status, Tracer

from jazzbot.config import Settings

# Seconds per export, retries included: bounds the wait when the collector is down,
# at shutdown too.
EXPORT_TIMEOUT = 2.0
# Our spans' tracer: their status descriptions are safe by construction.
TRACER_NAME = "jazzbot"

_tracer: Tracer = NoOpTracer()


def tracer() -> Tracer:
    """The agent's tracer: a no-op until start(), so spans cost nothing when off."""
    return _tracer


def start(
    exporter: SpanExporter, *, project: str, log_content: bool, batch: bool = True
) -> TracerProvider:
    """Send the agent's spans and the instrumented LLM calls to `exporter`."""
    global _tracer
    # Resource(), not Resource.create(): no OTEL_* variable may change the config.
    provider = TracerProvider(
        resource=Resource({ResourceAttributes.PROJECT_NAME: project})
    )
    if not log_content:
        exporter = _Redacting(exporter)
    # Batch: export runs in a background thread, never in a request. Simple: tests.
    processor = BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter)
    provider.add_span_processor(processor)
    # The provider is passed, never set globally: a global one can be set only once
    # per process, and nothing else should pick it up.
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
    """Flush what is pending, then stop. A no-op when tracing was off."""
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
    the status; TraceConfig does not mask those, and the message can echo user text
    (a provider's error body). Our own spans pass unchanged: their descriptions are
    a type or a tool's error_message, already free of user text.
    """

    def __init__(self, exporter: SpanExporter) -> None:
        self._exporter = exporter

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._exporter.export(
            [span if _is_ours(span) else _redact(span) for span in spans]
        )

    def shutdown(self) -> None:
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._exporter.force_flush(timeout_millis)


def _is_ours(span: ReadableSpan) -> bool:
    scope = span.instrumentation_scope
    return scope is not None and scope.name == TRACER_NAME


def _redact(span: ReadableSpan) -> ReadableSpan:
    # Relies on ReadableSpan's constructor (not a stable API): guarded by
    # test_llm_error_detail_is_redacted_without_log_content.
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
