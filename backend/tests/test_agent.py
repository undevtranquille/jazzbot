"""Agent loop: tool calls, max steps, unknown tool, LLM errors, traces (LLM mocked)."""

import asyncio
import io
import json
from collections.abc import Sequence
from typing import Any

import httpx2
import pytest
from llm_doubles import ScriptedLLM, final, lines, tool_call

from jazzbot.agent.agent import MAX_STEPS, Agent, AgentStepLimit, Tool
from jazzbot.llm.gateway import LLMError, LLMGateway
from jazzbot.llm.profiles import ActiveProfile

HISTORY = [{"role": "user", "content": "Who wrote Blue in Green?"}]
ENVELOPE = {"ts", "level", "event", "conversation_id", "run_id", "step"}


async def echo(text: str) -> str:
    return f"echo: {text}"


echo_tool = Tool(
    name="echo_tool",
    description="Returns its text.",
    parameters={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
    fn=echo,
)


def run(
    profile: ActiveProfile, handler: Any, tools: Sequence[Tool] = (echo_tool,)
) -> str:
    agent = Agent(LLMGateway(profile, mock_handler=handler), tools)
    return asyncio.run(agent.run(HISTORY))


def test_tool_call_then_final_answer(profile: ActiveProfile) -> None:
    llm = ScriptedLLM(tool_call("echo_tool"), final("Bill Evans wrote it."))

    reply = run(profile, llm)

    assert reply == "Bill Evans wrote it."
    first, second = llm.requests
    assert first["messages"][0]["role"] == "system"
    assert first["messages"][1:] == HISTORY
    assert [t["function"]["name"] for t in first["tools"]] == ["echo_tool"]
    # Turn 1 sees the model's tool call, then the tool's result.
    assert second["messages"][-2]["tool_calls"][0]["id"] == "call-1"
    assert second["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": "echo: Blue in Green",
    }


def test_traces_one_agent_step_per_turn_and_one_agent_run(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    run(profile, ScriptedLLM(tool_call("echo_tool"), final("Bill Evans wrote it.")))

    events = lines(stream)
    assert [(e["event"], e["step"]) for e in events] == [
        ("llm.call", 0),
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
