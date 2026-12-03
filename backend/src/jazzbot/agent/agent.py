"""ReAct loop over native tool calling; stateless: the caller passes all history."""

import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from jazzbot import traces
from jazzbot.llm.gateway import LLMGateway, Message, ToolCall

MAX_STEPS = 5
# Relative to the working directory: /app in the image, backend/ in tests.
SYSTEM_PROMPT = Path("prompts/system.md")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: Mapping[str, Any]  # JSON Schema of the arguments
    # Async: tools may do I/O without blocking the event loop.
    fn: Callable[..., Awaitable[str]]


class AgentStepLimit(Exception):
    """The model was still calling tools after MAX_STEPS turns."""


def _trace(event: str, error: BaseException | None, **fields: Any) -> None:
    level = logging.ERROR if error else logging.INFO
    traces.emit(
        event, level, **fields, error_type=type(error).__name__ if error else None
    )


class Agent:
    def __init__(self, gateway: LLMGateway, tools: Sequence[Tool]) -> None:
        self._gateway = gateway
        # Read once: a missing prompt fails at startup, not on the first question.
        self._system = SYSTEM_PROMPT.read_text(encoding="utf-8")
        self._tools = {tool.name: tool for tool in tools}
        # [] is fine: the gateway omits it, since the API rejects an empty array.
        self._schemas = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

    async def run(self, history: Sequence[Message]) -> str:
        """Answer the last message of `history`; raise AgentStepLimit after MAX_STEPS."""
        run_token = traces.run_id.set(str(uuid4()))
        messages: list[Message] = [
            {"role": "system", "content": self._system},
            *history,
        ]
        steps = 0
        tools_called: list[str] = []
        error: BaseException | None = None
        try:
            for step in range(MAX_STEPS):
                steps += 1
                reply = await self._step(step, messages, tools_called)
                if reply is not None:
                    return reply
            raise AgentStepLimit(f"no answer after {MAX_STEPS} steps")
        except BaseException as exc:
            error = exc
            raise
        finally:
            _trace(
                "agent.run",
                error,
                steps=steps,
                tools_available=list(self._tools),
                tools_called=tools_called,
            )
            traces.run_id.reset(run_token)

    async def _step(
        self, step: int, messages: list[Message], tools_called: list[str]
    ) -> str | None:
        """One turn: the final answer, or None once the tool results are appended."""
        step_token = traces.step.set(step)
        finish_reason = None
        called: list[str] = []
        error: BaseException | None = None
        try:
            completion = await self._gateway.complete(messages, self._schemas)
            finish_reason = completion.finish_reason
            if not completion.tool_calls:
                return completion.content or ""
            called = [call.name for call in completion.tool_calls]
            tools_called.extend(called)
            messages.append(
                {
                    "role": "assistant",
                    "content": completion.content,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.arguments,
                            },
                        }
                        for call in completion.tool_calls
                    ],
                }
            )
            for call in completion.tool_calls:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": await self._call_tool(call),
                    }
                )
            return None
        except BaseException as exc:
            error = exc
            raise
        finally:
            _trace(
                "agent.step", error, tools_called=called, finish_reason=finish_reason
            )
            traces.step.reset(step_token)

    async def _call_tool(self, call: ToolCall) -> str:
        tool = self._tools.get(call.name)
        if tool is None:
            # Returned, not raised: the model can correct itself next turn.
            available = ", ".join(self._tools) or "none"
            return f"Error: unknown tool '{call.name}'. Available tools: {available}."
        return await tool.fn(**json.loads(call.arguments))
