"""Agent loop: tool contract, tool errors, max steps, LLM errors, traces (LLM mocked)."""

import asyncio
import io
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any, cast

import httpx2
import pytest
from chart_doubles import ANNOTATED
from llm_doubles import ScriptedLLM, final, lines, tool_call, tool_calls
from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import AsyncEngine

from jazzbot.agent.agent import MAX_STEPS, Agent, AgentStepLimit
from jazzbot.agent.tools import contract as tools_module
from jazzbot.agent.tools import find_tune as find_tune_module
from jazzbot.agent.tools import get_chart as get_chart_module
from jazzbot.agent.tools import transpose_chart as transpose_chart_module
from jazzbot.agent.tools.contract import Tool
from jazzbot.charts.queries import Sheet
from jazzbot.charts.search import Row
from jazzbot.llm.gateway import LLMError, LLMGateway
from jazzbot.llm.profiles import ActiveProfile

HISTORY = [{"role": "user", "content": "Who wrote Invented Tune?"}]
ENVELOPE = {"ts", "level", "event", "conversation_id", "run_id", "step"}
TOOL_FIELDS = {
    "tool",
    "outcome",
    "duration_ms",
    "result_chars",
    "error_type",
    "error_message",
}
FAILED = "Error: tool 'echo_tool' failed. Do not retry; tell the user."
FIX_AND_RETRY = ". Fix the arguments and call the tool again."


class EchoIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str


class EchoOut(BaseModel):
    text: str


async def echo(args: EchoIn) -> EchoOut:
    return EchoOut(text=f"echo: {args.text}")


echo_tool = Tool(
    name="echo_tool",
    description="Returns its text.",
    input_model=EchoIn,
    output_models=(EchoOut,),
    fn=echo,
)


class OtherOut(BaseModel):
    count: int


async def other_output(args: EchoIn) -> OtherOut:
    return OtherOut(count=1)


async def raises(args: EchoIn) -> EchoOut:
    raise RuntimeError("catalogue offline")


async def hangs(args: EchoIn) -> EchoOut:
    await asyncio.sleep(60)
    return EchoOut(text=args.text)


async def wrong_output(args: EchoIn) -> EchoOut:
    return EchoIn(text=args.text)  # type: ignore[return-value]  # on purpose


def run(
    profile: ActiveProfile, handler: Any, tools: Sequence[Tool] = (echo_tool,)
) -> str:
    agent = Agent(LLMGateway(profile, mock_handler=handler), tools)
    return asyncio.run(agent.run(HISTORY))


def private(profile: ActiveProfile) -> ActiveProfile:
    # The prod setting (GDPR); the test profile logs content.
    return profile.model_copy(update={"log_content": False})


def tool_events(stream: io.StringIO) -> list[dict[str, Any]]:
    return [e for e in lines(stream) if e["event"] == "agent.tool"]


def test_tool_call_then_final_answer(profile: ActiveProfile) -> None:
    llm = ScriptedLLM(tool_call("echo_tool"), final("A. Nobody wrote it."))

    reply = run(profile, llm)

    assert reply == "A. Nobody wrote it."
    first, second = llm.requests
    assert first["messages"][0]["role"] == "system"
    assert first["messages"][1:] == HISTORY
    assert [t["function"]["name"] for t in first["tools"]] == ["echo_tool"]
    # Turn 1 sees the model's tool call, then the tool's output as JSON.
    assert second["messages"][-2]["tool_calls"][0]["id"] == "call-1"
    assert second["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": '{"text":"echo: Invented Tune"}',
    }


def test_tool_schema_is_generated_from_the_input_model(profile: ActiveProfile) -> None:
    llm = ScriptedLLM(final("ok"))

    run(profile, llm)

    # No title and no $ref: plain JSON Schema that OpenAI-compatible APIs accept.
    assert llm.requests[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "echo_tool",
                "description": "Returns its text.",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def test_a_field_named_title_is_kept_in_the_schema(profile: ActiveProfile) -> None:
    class FindIn(BaseModel):
        title: str

    llm = ScriptedLLM(final("ok"))

    run(profile, llm, tools=[replace(echo_tool, input_model=FindIn)])

    # Only the schema's own titles go: a field called "title" stays.
    parameters = llm.requests[0]["tools"][0]["function"]["parameters"]
    assert parameters == {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
    }


def test_nested_input_model_is_refused(profile: ActiveProfile) -> None:
    class Bar(BaseModel):
        chord: str

    class ChartIn(BaseModel):
        bars: list[Bar]

    with pytest.raises(ValueError, match="nested"):
        Agent(LLMGateway(profile), [replace(echo_tool, input_model=ChartIn)])


@pytest.mark.parametrize(
    ("arguments", "errors"),
    [
        ('{"text": ', None),  # the parser's message holds a position: not pinned
        ("{}", "text: Field required"),
        ('{"text": ["Kind of Blue"]}', "text: Input should be a valid string"),
        ('["Invented Tune"]', None),
        (
            '{"text": "Invented Tune", "year": 1999}',
            "year: Extra inputs are not permitted",  # the model needs the key
        ),
    ],
    ids=["broken_json", "missing", "wrong_type", "not_object", "unknown_field"],
)
def test_invalid_arguments_are_reported_to_the_model(
    profile: ActiveProfile, arguments: str, errors: str | None
) -> None:
    called: list[EchoIn] = []

    async def spy(args: EchoIn) -> EchoOut:
        called.append(args)
        return EchoOut(text=args.text)

    llm = ScriptedLLM(tool_calls(("echo_tool", arguments)), final("Let me retry."))

    # Returns: no exception, so no 500.
    reply = run(profile, llm, tools=[replace(echo_tool, fn=spy)])

    assert reply == "Let me retry."
    assert called == []  # the tool never sees invalid arguments
    content = llm.requests[1]["messages"][-1]["content"]
    assert content.startswith("Error: invalid arguments for 'echo_tool': ")
    assert content.endswith(FIX_AND_RETRY)
    if errors is not None:
        prefix = "Error: invalid arguments for 'echo_tool': "
        assert content == prefix + errors + FIX_AND_RETRY
    assert "Kind of Blue" not in content  # field and reason, never the value


@pytest.mark.parametrize("fn", [raises, hangs, wrong_output])
def test_tool_failure_is_reported_to_the_model(
    profile: ActiveProfile, monkeypatch: pytest.MonkeyPatch, fn: Any
) -> None:
    monkeypatch.setattr(tools_module, "TOOL_TIMEOUT", 0.01)
    llm = ScriptedLLM(tool_call("echo_tool"), final("The lookup failed, sorry."))

    reply = run(profile, llm, tools=[replace(echo_tool, fn=fn)])

    assert reply == "The lookup failed, sorry."
    assert llm.requests[1]["messages"][-1]["content"] == FAILED


def test_a_tool_may_return_any_of_its_outputs(profile: ActiveProfile) -> None:
    llm = ScriptedLLM(tool_call("echo_tool"), final("ok"))
    tool = replace(echo_tool, output_models=(EchoOut, OtherOut), fn=other_output)

    run(profile, llm, tools=[tool])

    assert llm.requests[1]["messages"][-1]["content"] == '{"count":1}'


def test_cancellation_is_not_caught_but_traced(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    async def cancelled(args: EchoIn) -> EchoOut:
        raise asyncio.CancelledError

    cancel_tool = replace(echo_tool, name="cancel_tool", fn=cancelled)
    llm = ScriptedLLM(
        tool_calls(("cancel_tool", '{"text": "A"}'), ("echo_tool", '{"text": "B"}')),
        final("never sent"),
    )

    # A cancelled request must stop, not become a tool error.
    with pytest.raises(asyncio.CancelledError):
        run(private(profile), llm, tools=[cancel_tool, echo_tool])
    assert len(llm.requests) == 1

    tool, step, agent_run = (e for e in lines(stream) if e["event"] != "llm.call")
    # The interrupted call is traced before the cancellation goes on.
    assert set(tool) == ENVELOPE | TOOL_FIELDS
    assert (tool["event"], tool["tool"], tool["outcome"], tool["level"]) == (
        "agent.tool",
        "cancel_tool",
        "error",
        "ERROR",
    )
    assert (tool["error_type"], tool["result_chars"]) == ("CancelledError", 0)
    # echo_tool never started: no agent.tool, and not counted as called.
    assert (step["event"], step["error_type"]) == ("agent.step", "CancelledError")
    assert step["tools_called"] == ["cancel_tool"]
    assert (agent_run["event"], agent_run["error_type"]) == (
        "agent.run",
        "CancelledError",
    )
    assert agent_run["tools_called"] == ["cancel_tool"]


def test_two_calls_in_one_message_give_two_tool_messages_in_order(
    profile: ActiveProfile,
) -> None:
    llm = ScriptedLLM(
        tool_calls(("echo_tool", '{"text": "A"}'), ("echo_tool", '{"text": "B"}')),
        final("Both done."),
    )

    run(profile, llm)

    *_, assistant, first, second = llm.requests[1]["messages"]
    assert [c["id"] for c in assistant["tool_calls"]] == ["call-1", "call-2"]
    assert first == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": '{"text":"echo: A"}',
    }
    assert second == {
        "role": "tool",
        "tool_call_id": "call-2",
        "content": '{"text":"echo: B"}',
    }


def test_two_calls_in_one_step_give_two_agent_tool_traces_in_order(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    llm = ScriptedLLM(
        tool_calls(("echo_tool", '{"text": "A"}'), ("no_such_tool", "{}")),
        final("Both done."),
    )

    run(private(profile), llm)

    events = [e for e in lines(stream) if e["event"] in {"agent.tool", "agent.step"}]
    assert [(e["event"], e.get("tool"), e["step"]) for e in events] == [
        ("agent.tool", "echo_tool", 0),
        ("agent.tool", "no_such_tool", 0),
        ("agent.step", None, 0),
        ("agent.step", None, 1),
    ]
    assert [e.get("outcome") for e in events[:2]] == ["ok", "unknown"]
    assert events[2]["tools_called"] == ["echo_tool", "no_such_tool"]


def test_tool_timeout_is_traced_as_an_error(
    profile: ActiveProfile, stream: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools_module, "TOOL_TIMEOUT", 0.05)
    llm = ScriptedLLM(tool_call("echo_tool"), final("The lookup failed, sorry."))

    run(private(profile), llm, tools=[replace(echo_tool, fn=hangs)])

    [event] = tool_events(stream)
    assert (event["outcome"], event["level"], event["error_type"]) == (
        "error",
        "ERROR",
        "TimeoutError",
    )
    assert event["error_message"] == FAILED
    # Cut at the limit (50 ms), with some slack for the event loop's clock.
    assert 40 <= event["duration_ms"] < 1000


def test_an_unknown_key_name_never_reaches_a_trace(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    # The model may turn the user's words into a key: the name is content too.
    llm = ScriptedLLM(
        tool_calls(("echo_tool", '{"text": "a", "Zzzz Qqqq": 1}')), final("done")
    )

    run(private(profile), llm)

    [event] = tool_events(stream)
    assert event["error_message"] == "arguments: Extra inputs are not permitted"
    assert "Zzzz" not in stream.getvalue()


@pytest.mark.parametrize(
    ("message", "fn", "outcome", "level", "error_type", "error_message"),
    [
        (tool_call("echo_tool"), echo, "ok", "INFO", None, None),
        (
            tool_calls(("echo_tool", '{"text": ["Kind of Blue"]}')),
            echo,
            "invalid_args",
            "WARNING",
            "ValidationError",
            "text: Input should be a valid string",
        ),
        (tool_call("echo_tool"), raises, "error", "ERROR", "RuntimeError", FAILED),
        (
            tool_call("no_such_tool"),
            echo,
            "unknown",
            "INFO",
            None,
            # The model's name for the tool stays out: it may hold the user's words.
            "Error: unknown tool. Available tools: echo_tool.",
        ),
    ],
    ids=["ok", "invalid_args", "error", "unknown"],
)
def test_one_agent_tool_trace_per_call(
    profile: ActiveProfile,
    stream: io.StringIO,
    message: dict[str, Any],
    fn: Any,
    outcome: str,
    level: str,
    error_type: str | None,
    error_message: str | None,
) -> None:
    llm = ScriptedLLM(message, final("done"))

    run(private(profile), llm, tools=[replace(echo_tool, fn=fn)])

    [event] = tool_events(stream)
    assert set(event) == ENVELOPE | TOOL_FIELDS  # no arguments, no error_detail
    assert event["step"] == 0  # emitted inside the step, with its run_id
    assert event["run_id"] is not None
    assert event["tool"] == message["tool_calls"][0]["function"]["name"]
    assert (event["outcome"], event["level"]) == (outcome, level)
    assert (event["error_type"], event["error_message"]) == (error_type, error_message)
    assert isinstance(event["duration_ms"], int) and event["duration_ms"] >= 0
    sent = llm.requests[1]["messages"][-1]["content"]
    assert event["result_chars"] == len(sent)
    assert "Kind of Blue" not in stream.getvalue()  # no argument value anywhere


def test_agent_tool_trace_has_arguments_with_log_content(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    assert profile.log_content  # the test profile, as dev
    run(profile, ScriptedLLM(tool_call("echo_tool"), final("done")))

    [event] = tool_events(stream)
    assert event["arguments"] == '{"text": "Invented Tune"}'
    assert "error_detail" not in event  # no exception, no detail


@pytest.mark.parametrize("log_content", [True, False], ids=["on", "off"])
def test_error_detail_only_with_log_content(
    profile: ActiveProfile, stream: io.StringIO, log_content: bool
) -> None:
    profile = profile.model_copy(update={"log_content": log_content})
    llm = ScriptedLLM(tool_call("echo_tool"), final("done"))

    run(profile, llm, tools=[replace(echo_tool, fn=raises)])

    [event] = tool_events(stream)
    assert event["error_type"] == "RuntimeError"
    if log_content:
        assert event["error_detail"] == "catalogue offline"
    else:
        assert "error_detail" not in event
        assert "arguments" not in event
        assert "catalogue offline" not in stream.getvalue()


def test_traces_one_agent_step_per_turn_and_one_agent_run(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    run(profile, ScriptedLLM(tool_call("echo_tool"), final("A. Nobody wrote it.")))

    events = lines(stream)
    assert [(e["event"], e["step"]) for e in events] == [
        ("llm.call", 0),
        ("agent.tool", 0),
        ("agent.step", 0),
        ("llm.call", 1),
        ("agent.step", 1),
        ("agent.run", None),
    ]
    [run_id] = {e["run_id"] for e in events}  # one run_id, llm.call included
    assert run_id is not None
    step0, step1 = (e for e in events if e["event"] == "agent.step")
    assert set(step0) == ENVELOPE | {"tools_called", "finish_reason", "error_type"}
    assert (step0["tools_called"], step0["finish_reason"]) == (
        ["echo_tool"],
        "tool_calls",
    )
    assert (step1["tools_called"], step1["finish_reason"]) == ([], "stop")
    agent_run = events[-1]
    assert set(agent_run) == ENVELOPE | {
        "steps",
        "tools_available",
        "tools_called",
        "error_type",
    }
    assert agent_run["steps"] == 2
    assert agent_run["tools_available"] == ["echo_tool"]
    assert agent_run["tools_called"] == ["echo_tool"]
    assert agent_run["error_type"] is None


def test_stops_after_max_steps(profile: ActiveProfile, stream: io.StringIO) -> None:
    llm = ScriptedLLM(*[tool_call("echo_tool")] * 10)  # never answers

    with pytest.raises(AgentStepLimit):
        run(profile, llm)

    assert len(llm.requests) == MAX_STEPS == 5
    agent_run = lines(stream)[-1]
    assert agent_run["event"] == "agent.run"
    assert agent_run["error_type"] == "AgentStepLimit"
    assert agent_run["steps"] == 5
    assert agent_run["tools_called"] == ["echo_tool"] * 5


def test_unknown_tool_is_reported_to_the_model(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    llm = ScriptedLLM(tool_call("no_such_tool"), final("I could not look it up."))

    reply = run(profile, llm)

    assert reply == "I could not look it up."
    result = llm.requests[1]["messages"][-1]
    assert (result["role"], result["tool_call_id"]) == ("tool", "call-1")
    assert "unknown tool 'no_such_tool'" in result["content"]
    assert "echo_tool" in result["content"]  # so the model can correct itself
    assert lines(stream)[-1]["error_type"] is None


def test_llm_error_ends_the_run_and_is_traced(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    bodies: list[dict[str, Any]] = []

    def server_error(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(500, json={"error": {"message": "upstream down"}})

    assert profile.max_retries == 0  # one request, one agent.step
    with pytest.raises(LLMError) as raised:
        run(profile, server_error, tools=[])  # no tools, as in prod

    assert type(raised.value) is LLMError  # passed through unchanged, not wrapped
    [body] = bodies
    assert "tools" not in body  # an empty array is rejected by the API
    *_, agent_step, agent_run = lines(stream)
    assert (agent_step["event"], agent_step["error_type"]) == ("agent.step", "LLMError")
    assert (agent_run["event"], agent_run["error_type"]) == ("agent.run", "LLMError")
    assert agent_run["steps"] == 1


@pytest.mark.parametrize("content", ["", " \n", None], ids=["empty", "blank", "null"])
def test_empty_answer_is_an_llm_error_and_is_traced(
    profile: ActiveProfile, stream: io.StringIO, content: str | None
) -> None:
    llm = ScriptedLLM({"role": "assistant", "content": content})

    with pytest.raises(LLMError, match="empty"):
        run(profile, llm)

    llm_call, step, agent_run = lines(stream)
    # The call itself worked: the answer is what cannot be used.
    assert (llm_call["event"], llm_call["status"]) == ("llm.call", "ok")
    assert (step["event"], step["level"], step["error_type"]) == (
        "agent.step",
        "ERROR",
        "LLMError",
    )
    assert (agent_run["event"], agent_run["level"], agent_run["error_type"]) == (
        "agent.run",
        "ERROR",
        "LLMError",
    )


class StubEngine:
    """Stands in for the engine: the queries are stubbed, the connection unused."""

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[None]:
        yield None


def chart_tools(monkeypatch: pytest.MonkeyPatch) -> list[Tool]:
    # Invented tune (tests/chart_doubles.py); the queries are stubbed, no database.
    async def candidates(conn: object, title: str) -> list[Row]:
        return [
            Row(
                id=7,
                title="Aaaa Bbbb",
                composers="Cccc, D.",
                year=1999,
                similarity=1.0,
                word_similarity=1.0,
            )
        ]

    async def sheet(conn: object, sheet_id: int) -> Sheet:
        return Sheet(
            id=7,
            title="Aaaa Bbbb",
            composers="Cccc, D.",
            year=1999,
            tonality="e-",
            time_signature="3/4",
            source="Invented Source",
            license="CC0-1.0",
            humdrum=ANNOTATED,
        )

    monkeypatch.setattr(find_tune_module, "find_candidates", candidates)
    monkeypatch.setattr(get_chart_module, "get_sheet", sheet)
    engine = cast(AsyncEngine, StubEngine())
    return [
        find_tune_module.build_find_tune(engine),
        get_chart_module.build_get_chart(engine),
        transpose_chart_module.build_transpose_chart(engine),
    ]


def test_find_tune_then_get_chart_traces_no_content_without_log_content(
    profile: ActiveProfile, stream: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = ScriptedLLM(
        tool_calls(("find_tune", '{"title": "Aaaa Bbbb"}')),
        tool_calls(("get_chart", '{"chart_id": 7}')),
        final("Here it is."),
    )

    run(private(profile), llm, tools=chart_tools(monkeypatch))

    # Both tools really ran: the model received the chart.
    assert "**jazz" in llm.requests[2]["messages"][-1]["content"]
    events = lines(stream)
    assert [(e["event"], e.get("tool"), e.get("outcome")) for e in events] == [
        ("llm.call", None, None),
        ("agent.tool", "find_tune", "ok"),
        ("agent.step", None, None),
        ("llm.call", None, None),
        ("agent.tool", "get_chart", "ok"),
        ("agent.step", None, None),
        ("llm.call", None, None),
        ("agent.step", None, None),
        ("agent.run", None, None),
    ]
    assert events[-1]["tools_called"] == ["find_tune", "get_chart"]
    raw = stream.getvalue()
    # No searched title, no metadata, no chart text.
    for text in ("Aaaa", "Cccc", "**jazz", "E-:min7"):
        assert text not in raw


def transpose_result(
    profile: ActiveProfile, monkeypatch: pytest.MonkeyPatch, arguments: dict[str, Any]
) -> str:
    """What the model reads after one transpose_chart call."""
    llm = ScriptedLLM(
        tool_calls(("transpose_chart", json.dumps(arguments))), final("Here it is.")
    )
    run(profile, llm, tools=chart_tools(monkeypatch))
    content: str = llm.requests[1]["messages"][-1]["content"]
    return content


def test_transpose_chart_by_id(
    profile: ActiveProfile, monkeypatch: pytest.MonkeyPatch
) -> None:
    arguments = {"chart_id": 7, "source_key": "Ebm", "target_key": "Em"}

    result = json.loads(transpose_result(profile, monkeypatch, arguments))

    assert {k: v for k, v in result.items() if k != "humdrum"} == {
        "status": "found",
        "chart_id": 7,
        "title": "Aaaa Bbbb",
        "composers": "Cccc, D.",
        "year": 1999,
        "tonality": "Em",
        "time_signature": "3/4",
        "source": "Invented Source",
        "license": "CC0-1.0",
    }
    assert {"*e:", "2.E:min7"} <= set(result["humdrum"].split("\n"))


@pytest.mark.parametrize(
    ("chart", "warnings"),
    [
        ({"humdrum": "**jazz\n*M4/4\n*C:\n1C\n==\n*-\n"}, []),
        ({"chords": "C"}, ["meter_assumed"]),  # the same chart, typed
    ],
)
def test_transpose_chart_given(
    profile: ActiveProfile,
    monkeypatch: pytest.MonkeyPatch,
    chart: dict[str, str],
    warnings: list[str],
) -> None:
    arguments = {**chart, "source_key": "C", "target_key": "D"}

    result = json.loads(transpose_result(profile, monkeypatch, arguments))

    assert result == {
        "status": "found",
        "chart_id": None,
        "title": None,
        "composers": None,
        "year": None,
        "tonality": "D",
        "time_signature": "4/4",
        "source": None,
        "license": None,
        "humdrum": "**jazz\n*M4/4\n*D:\n1D\n==\n*-\n",
        "warnings": warnings,
    }


def test_transpose_chart_refusal_reaches_the_model_and_only_its_code_the_trace(
    profile: ActiveProfile, stream: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    arguments = {"chart_id": 7, "source_key": "Ebm", "target_key": "Zz"}

    result = transpose_result(private(profile), monkeypatch, arguments)

    assert json.loads(result) == {
        "status": "invalid_args",
        "reason": "unknown_key",
        "message": "unknown key 'Zz'; write a letter A-G, then b or # if any,"
        " then m for minor (Eb, F#m)",
    }
    (event,) = tool_events(stream)
    assert (event["outcome"], event["error_message"]) == ("invalid_args", "unknown_key")
    assert "Zz" not in stream.getvalue()  # the message repeats the argument
