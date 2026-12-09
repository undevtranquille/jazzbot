"""Agent loop: tool contract, tool errors, max steps, LLM errors, traces (LLM mocked)."""

import asyncio
import io
import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import httpx2
import pytest
from llm_doubles import ScriptedLLM, final, lines, tool_call, tool_calls
from pydantic import BaseModel, ConfigDict

from jazzbot.agent.agent import MAX_STEPS, Agent, AgentStepLimit
from jazzbot.agent.tools import contract as tools_module
from jazzbot.agent.tools.contract import Tool
from jazzbot.llm.gateway import LLMError, LLMGateway
from jazzbot.llm.profiles import ActiveProfile

HISTORY = [{"role": "user", "content": "Who wrote Blue in Green?"}]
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
    output_model=EchoOut,
    fn=echo,
)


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
    llm = ScriptedLLM(tool_call("echo_tool"), final("Bill Evans wrote it."))

    reply = run(profile, llm)

    assert reply == "Bill Evans wrote it."
    first, second = llm.requests
    assert first["messages"][0]["role"] == "system"
    assert first["messages"][1:] == HISTORY
    assert [t["function"]["name"] for t in first["tools"]] == ["echo_tool"]
    # Turn 1 sees the model's tool call, then the tool's output as JSON.
    assert second["messages"][-2]["tool_calls"][0]["id"] == "call-1"
    assert second["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": '{"text":"echo: Blue in Green"}',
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
        ('["Blue in Green"]', None),
        (
            '{"text": "Blue in Green", "year": 1959}',
            "year: Extra inputs are not permitted",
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


def test_cancellation_is_not_caught(profile: ActiveProfile) -> None:
    async def cancelled(args: EchoIn) -> EchoOut:
        raise asyncio.CancelledError

    llm = ScriptedLLM(tool_call("echo_tool"), final("never sent"))

    # A cancelled request must stop, not become a tool error.
    with pytest.raises(asyncio.CancelledError):
        run(profile, llm, tools=[replace(echo_tool, fn=cancelled)])
    assert len(llm.requests) == 1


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
            "Error: unknown tool 'no_such_tool'. Available tools: echo_tool.",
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
    assert event["arguments"] == '{"text": "Blue in Green"}'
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
    run(profile, ScriptedLLM(tool_call("echo_tool"), final("Bill Evans wrote it.")))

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
