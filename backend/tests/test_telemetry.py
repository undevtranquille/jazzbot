"""OpenTelemetry spans of a turn (in-memory exporter, LLM mocked, no collector)."""

import asyncio
import io
import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from typing import Any

import httpx2
import pytest
from llm_doubles import (
    ScriptedLLM,
    final,
    lines,
    server_error,
    timeout,
    tool_calls,
)
from openinference.semconv.resource import ResourceAttributes
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode
from test_agent import (
    FAILED,
    EchoIn,
    EchoOut,
    chart_tools,
    chart_turn,
    echo,
    echo_tool,
    private,
    raises,
)

from jazzbot import telemetry, traces
from jazzbot.agent.agent import MAX_STEPS, Agent, AgentStepLimit
from jazzbot.agent.tools.contract import Tool
from jazzbot.llm.gateway import LLMError, LLMGateway, LLMTimeout
from jazzbot.llm.profiles import ActiveProfile

KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
AGENT = OpenInferenceSpanKindValues.AGENT.value
CHAIN = OpenInferenceSpanKindValues.CHAIN.value
LLM = OpenInferenceSpanKindValues.LLM.value
TOOL = OpenInferenceSpanKindValues.TOOL.value
REDACTED = "__REDACTED__"
# Invented names only: the repository is public.
QUESTION = [{"role": "user", "content": "Who wrote Aaaa Bbbb?"}]
CALL = tool_calls(("echo_tool", '{"text": "Aaaa Bbbb"}'))
REPLY = "Cccc, D. wrote it."

Tracing = Callable[[bool], InMemorySpanExporter]


@pytest.fixture
def tracing() -> Iterator[Tracing]:
    """Start tracing into memory, with or without content; stopped after the test."""
    providers = []

    def start(log_content: bool) -> InMemorySpanExporter:
        exporter = InMemorySpanExporter()
        providers.append(
            # Synchronous export: the spans are there as soon as the turn ends.
            telemetry.start(
                exporter, project="dev", log_content=log_content, batch=False
            )
        )
        return exporter

    yield start
    for provider in providers:
        telemetry.stop(provider)


def turn(
    profile: ActiveProfile, handler: Any, tools: Sequence[Tool] = (echo_tool,)
) -> str:
    """One agent turn on QUESTION."""
    agent = Agent(LLMGateway(profile, mock_handler=handler), tools)
    return asyncio.run(agent.run(QUESTION))


def attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def of_kind(spans: Sequence[ReadableSpan], kind: str) -> list[ReadableSpan]:
    """The spans of one kind, in start order."""
    found = [s for s in spans if attrs(s)[KIND] == kind]
    return sorted(found, key=lambda s: s.start_time or 0)


def parent_id(span: ReadableSpan) -> int | None:
    return span.parent.span_id if span.parent else None


def span_id(span: ReadableSpan) -> int:
    assert span.context is not None
    return span.context.span_id


def dump(spans: Sequence[ReadableSpan]) -> str:
    """Everything a span exports as text: attributes, events, status descriptions."""
    return json.dumps(
        [
            {
                "attributes": attrs(s),
                "events": [dict(e.attributes or {}) for e in s.events],
                "status": s.status.description,
            }
            for s in spans
        ],
        default=str,
    )


def test_direct_answer_is_agent_then_chain_then_llm(
    profile: ActiveProfile, tracing: Tracing
) -> None:
    exporter = tracing(True)

    turn(profile, ScriptedLLM(final(REPLY)))

    spans = exporter.get_finished_spans()
    assert len(spans) == 3
    [agent_run], [step], [llm] = (of_kind(spans, k) for k in (AGENT, CHAIN, LLM))
    assert (agent_run.name, step.name) == ("agent.run", "agent.step")
    assert agent_run.parent is None
    assert parent_id(step) == span_id(agent_run)
    assert parent_id(llm) == span_id(step)
    assert len({s.context.trace_id for s in spans if s.context}) == 1
    assert {s.status.status_code for s in spans} == {StatusCode.OK}
    project = agent_run.resource.attributes[ResourceAttributes.PROJECT_NAME]
    assert project == "dev"


def test_tool_span_is_a_child_of_its_step(
    profile: ActiveProfile, tracing: Tracing
) -> None:
    exporter = tracing(True)

    turn(profile, ScriptedLLM(CALL, final(REPLY)))

    spans = exporter.get_finished_spans()
    step0, step1 = of_kind(spans, CHAIN)
    llm0, llm1 = of_kind(spans, LLM)
    [tool] = of_kind(spans, TOOL)
    assert tool.name == "agent.tool"
    assert parent_id(tool) == span_id(step0)
    assert (parent_id(llm0), parent_id(llm1)) == (span_id(step0), span_id(step1))
    assert attrs(tool)[SpanAttributes.TOOL_NAME] == "echo_tool"
    assert json.loads(attrs(tool)[SpanAttributes.METADATA]) == {"outcome": "ok"}
    assert tool.status.status_code is StatusCode.OK


def test_two_tools_in_one_step_are_two_children_of_that_step(
    profile: ActiveProfile, tracing: Tracing
) -> None:
    exporter = tracing(True)
    other = replace(echo_tool, name="other_tool")
    llm = ScriptedLLM(
        tool_calls(("echo_tool", '{"text": "A"}'), ("other_tool", '{"text": "B"}')),
        final("Both done."),
    )

    turn(profile, llm, tools=[echo_tool, other])

    spans = exporter.get_finished_spans()
    step0, _ = of_kind(spans, CHAIN)
    first, second = of_kind(spans, TOOL)
    assert parent_id(first) == parent_id(second) == span_id(step0)
    names = [attrs(t)[SpanAttributes.TOOL_NAME] for t in (first, second)]
    assert names == ["echo_tool", "other_tool"]  # in call order


@pytest.mark.parametrize(
    ("message", "fn", "outcome", "status", "description"),
    [
        (CALL, echo, "ok", StatusCode.OK, None),
        (
            tool_calls(("echo_tool", '{"text": ["Aaaa Bbbb"]}')),
            echo,
            "invalid_args",
            StatusCode.ERROR,
            "text: Input should be a valid string",
        ),
        (CALL, raises, "error", StatusCode.ERROR, FAILED),
        (
            tool_calls(("no_such_tool", '{"text": "Aaaa Bbbb"}')),
            echo,
            "unknown",
            StatusCode.ERROR,
            # The model's name for the tool stays out: it may hold the user's words.
            "Error: unknown tool. Available tools: echo_tool.",
        ),
    ],
    ids=["ok", "invalid_args", "error", "unknown"],
)
def test_tool_outcome_sets_the_tool_status(
    profile: ActiveProfile,
    tracing: Tracing,
    message: dict[str, Any],
    fn: Any,
    outcome: str,
    status: StatusCode,
    description: str | None,
) -> None:
    exporter = tracing(True)

    turn(profile, ScriptedLLM(message, final("done")), [replace(echo_tool, fn=fn)])

    spans = exporter.get_finished_spans()
    [tool] = of_kind(spans, TOOL)
    assert json.loads(attrs(tool)[SpanAttributes.METADATA]) == {"outcome": outcome}
    # The description is the log's error_message: never an argument value.
    assert (tool.status.status_code, tool.status.description) == (status, description)
    # The model got the error as text and answered: the turn itself succeeded.
    for span in of_kind(spans, CHAIN) + of_kind(spans, AGENT):
        assert span.status.status_code is StatusCode.OK


def test_an_unknown_key_name_never_reaches_a_span(
    profile: ActiveProfile, tracing: Tracing
) -> None:
    # The model may turn the user's words into a key or a tool name: content too.
    exporter = tracing(False)
    llm = ScriptedLLM(
        tool_calls(
            ("echo_tool", '{"text": "a", "Zzzz Qqqq": 1}'), ("no_such_tool", "{}")
        ),
        final("done"),
    )

    turn(private(profile), llm)

    spans = exporter.get_finished_spans()
    invalid, unknown = of_kind(spans, TOOL)
    assert invalid.status.description == "arguments: Extra inputs are not permitted"
    assert SpanAttributes.TOOL_NAME not in attrs(unknown)
    raw = dump(spans)
    assert "Zzzz" not in raw
    assert "no_such_tool" not in raw


@pytest.mark.parametrize(
    ("handler", "error"),
    [(server_error, LLMError), (timeout, LLMTimeout)],
    ids=["error", "timeout"],
)
def test_llm_failure_marks_llm_step_and_run_as_error(
    profile: ActiveProfile,
    tracing: Tracing,
    handler: Callable[[httpx2.Request], httpx2.Response],
    error: type[LLMError],
) -> None:
    exporter = tracing(True)

    with pytest.raises(error):
        turn(profile, handler)

    spans = exporter.get_finished_spans()
    assert len(spans) == 3  # finished: every span was ended
    [llm], [step], [agent_run] = (of_kind(spans, k) for k in (LLM, CHAIN, AGENT))
    assert llm.status.status_code is StatusCode.ERROR
    for span in (step, agent_run):
        assert (span.status.status_code, span.status.description) == (
            StatusCode.ERROR,
            error.__name__,
        )


def test_step_limit_marks_only_the_run_as_error(
    profile: ActiveProfile, tracing: Tracing
) -> None:
    exporter = tracing(True)

    with pytest.raises(AgentStepLimit):
        turn(profile, ScriptedLLM(*[CALL] * MAX_STEPS))

    spans = exporter.get_finished_spans()
    steps = of_kind(spans, CHAIN)
    assert len(steps) == MAX_STEPS
    assert {s.status.status_code for s in steps} == {StatusCode.OK}
    [agent_run] = of_kind(spans, AGENT)
    assert (agent_run.status.status_code, agent_run.status.description) == (
        StatusCode.ERROR,
        "AgentStepLimit",
    )


def test_cancellation_closes_every_open_span_as_error(
    profile: ActiveProfile, tracing: Tracing
) -> None:
    async def cancelled(args: EchoIn) -> EchoOut:
        raise asyncio.CancelledError

    exporter = tracing(False)
    cancel_tool = replace(echo_tool, name="cancel_tool", fn=cancelled)
    llm = ScriptedLLM(
        tool_calls(("cancel_tool", '{"text": "A"}'), ("echo_tool", '{"text": "B"}')),
        final("never sent"),
    )

    with pytest.raises(asyncio.CancelledError):
        turn(private(profile), llm, tools=[cancel_tool, echo_tool])

    spans = exporter.get_finished_spans()
    assert len(spans) == 4  # LLM, the cancelled tool, its step, the run: all ended
    [llm_span] = of_kind(spans, LLM)
    assert llm_span.status.status_code is StatusCode.OK  # the call itself worked
    # echo_tool never started: no span.
    [tool] = of_kind(spans, TOOL)
    assert attrs(tool)[SpanAttributes.TOOL_NAME] == "cancel_tool"
    for span in (tool, *of_kind(spans, CHAIN), *of_kind(spans, AGENT)):
        assert (span.status.status_code, span.status.description) == (
            StatusCode.ERROR,
            "CancelledError",
        )


def test_no_content_without_log_content(
    profile: ActiveProfile, tracing: Tracing, monkeypatch: pytest.MonkeyPatch
) -> None:
    exporter = tracing(False)
    llm = chart_turn()

    turn(private(profile), llm, tools=chart_tools(monkeypatch))

    # Both tools really ran: the model received the chart.
    assert "**jazz" in llm.requests[2]["messages"][-1]["content"]
    spans = exporter.get_finished_spans()
    assert len(of_kind(spans, TOOL)) == 2
    for span in spans:
        for key, value in attrs(span).items():
            assert not key.startswith(
                (
                    SpanAttributes.LLM_INPUT_MESSAGES,
                    SpanAttributes.LLM_OUTPUT_MESSAGES,
                    SpanAttributes.LLM_TOOLS,
                )
            ), key
            if key in (SpanAttributes.INPUT_VALUE, SpanAttributes.OUTPUT_VALUE):
                assert value == REDACTED
    raw = dump(spans)
    # No searched title, no metadata, no chart text.
    for text in ("Aaaa", "Cccc", "**jazz", "E-:min7"):
        assert text not in raw


def test_llm_error_detail_is_redacted_without_log_content(
    profile: ActiveProfile, tracing: Tracing
) -> None:
    # Provider error bodies may echo the user's words: the SDK puts them in str(exc).
    def echoing_error(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500, json={"error": {"message": "Aaaa Bbbb"}})

    exporter = tracing(False)

    with pytest.raises(LLMError):
        turn(private(profile), echoing_error)

    spans = exporter.get_finished_spans()
    [llm] = of_kind(spans, LLM)
    assert (llm.status.status_code, llm.status.description) == (
        StatusCode.ERROR,
        "InternalServerError",
    )
    for event in llm.events:
        assert set(event.attributes or {}) == {"exception.type"}
    assert "Aaaa" not in dump(spans)


def test_content_with_log_content(profile: ActiveProfile, tracing: Tracing) -> None:
    exporter = tracing(True)

    turn(profile, ScriptedLLM(CALL, final(REPLY)))

    spans = exporter.get_finished_spans()
    [agent_run] = of_kind(spans, AGENT)
    assert attrs(agent_run)[SpanAttributes.INPUT_VALUE] == QUESTION[-1]["content"]
    assert attrs(agent_run)[SpanAttributes.OUTPUT_VALUE] == REPLY
    [tool] = of_kind(spans, TOOL)
    assert attrs(tool)[SpanAttributes.INPUT_VALUE] == '{"text": "Aaaa Bbbb"}'
    assert attrs(tool)[SpanAttributes.OUTPUT_VALUE] == '{"text":"echo: Aaaa Bbbb"}'
    _, last_llm = of_kind(spans, LLM)
    llm_attrs = attrs(last_llm)
    assert llm_attrs["llm.input_messages.0.message.role"] == "system"
    assert llm_attrs["llm.output_messages.0.message.content"] == REPLY


def test_session_id_is_the_conversation_id(
    profile: ActiveProfile, tracing: Tracing
) -> None:
    exporter = tracing(True)
    token = traces.conversation_id.set("conversation-1")
    try:
        turn(profile, ScriptedLLM(final("ok")))
    finally:
        traces.conversation_id.reset(token)

    spans = exporter.get_finished_spans()
    [agent_run] = of_kind(spans, AGENT)
    assert attrs(agent_run)[SpanAttributes.SESSION_ID] == "conversation-1"
    # On the root only: Phoenix reads it from any span of the trace.
    others = [s for s in spans if s is not agent_run]
    assert all(SpanAttributes.SESSION_ID not in attrs(s) for s in others)


def test_llm_span_carries_model_and_tokens(
    profile: ActiveProfile, tracing: Tracing
) -> None:
    exporter = tracing(False)

    # The test profile's own mock: it reports usage (1 + 1 = 2).
    asyncio.run(LLMGateway(private(profile)).complete(QUESTION))

    [llm] = exporter.get_finished_spans()
    llm_attrs = attrs(llm)
    assert llm_attrs[SpanAttributes.LLM_MODEL_NAME] == "mock-model"
    assert llm_attrs[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 1
    assert llm_attrs[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 1
    assert llm_attrs[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 2


def test_log_trace_id_is_the_span_trace_id(
    profile: ActiveProfile, tracing: Tracing, stream: io.StringIO
) -> None:
    exporter = tracing(True)

    turn(profile, ScriptedLLM(CALL, final("ok")))

    [agent_run] = of_kind(exporter.get_finished_spans(), AGENT)
    assert agent_run.context is not None
    events = lines(stream)
    assert {e["event"] for e in events} == {
        "llm.call",
        "agent.tool",
        "agent.step",
        "agent.run",
    }
    assert {e["trace_id"] for e in events} == {
        format(agent_run.context.trace_id, "032x")
    }
