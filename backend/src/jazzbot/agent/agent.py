"""ReAct loop over native tool calling; stateless: the caller passes all history."""

import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

from jazzbot import traces
from jazzbot.agent.tools.contract import (
    Outcome,
    Tool,
    ToolResult,
    ToolRun,
    call_tool,
    input_schema,
)
from jazzbot.llm.gateway import LLMError, LLMGateway, Message, ToolCall

MAX_STEPS = 5
# Relative to the working directory: /app in the image, backend/ in tests.
SYSTEM_PROMPT = Path("prompts/system.md")
# By outcome, not by error_type: invalid_args has one (ValidationError) yet is only a
# WARNING, since the model may correct its arguments; ERROR: the tool failed or was
# cancelled.
_TOOL_LEVELS: dict[Outcome, int] = {
    "ok": logging.INFO,
    "unknown": logging.INFO,
    "invalid_args": logging.WARNING,
    "error": logging.ERROR,
}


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
                    "parameters": input_schema(tool.input_model),
                },
            }
            for tool in tools
        ]

    async def run(self, history: Sequence[Message]) -> str:
        """Answer the last message of `history`; raise AgentStepLimit after MAX_STEPS,
        LLMError on an LLM failure or an empty answer."""
        run_token = traces.run_id.set(str(uuid4()))
        messages: list[Message] = [
            {"role": "system", "content": self._system},
            *history,
        ]
        steps = 0
        tools_called: list[str] = []
        error: BaseException | None = None
        try:
            # The traced `step` is this 0-based index; agent.run's `steps` is a count.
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
                reply = completion.content or ""
                if not reply.strip():
                    # Nothing to show or store: an unusable answer, as with no choices.
                    raise LLMError("LLM answer is empty")
                return reply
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
                # Counted as it starts: after a cancellation, the rest never ran.
                called.append(call.name)
                tools_called.append(call.name)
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
        """Run one call; every failure comes back as text for the model, never raised."""
        start = time.perf_counter()
        tool = self._tools.get(call.name)
        if tool is None:
            # The model can correct itself next turn.
            available = ", ".join(self._tools) or "none"
            content = (
                f"Error: unknown tool '{call.name}'. Available tools: {available}."
            )
            run = ToolRun(
                ToolResult(content, is_error=True), "unknown", error_message=content
            )
        else:
            try:
                run = await call_tool(tool, call.arguments)
            except BaseException as exc:
                # Only a cancellation gets here: trace the interrupted call, go on.
                self._trace_tool(call, ToolRun(ToolResult(""), "error", exc), start)
                raise
        self._trace_tool(call, run, start)
        return run.result.content

    def _trace_tool(self, call: ToolCall, run: ToolRun, start: float) -> None:
        fields: dict[str, Any] = {
            "tool": call.name,
            "outcome": run.outcome,
            "duration_ms": round((time.perf_counter() - start) * 1000),
            "result_chars": len(run.result.content),
            "error_type": type(run.error).__name__ if run.error else None,
            "error_message": run.error_message,
        }
        # GDPR, as llm.call: arguments and exception texts may carry user content.
        if self._gateway.log_content:
            fields["arguments"] = call.arguments
            if run.error is not None:
                fields["error_detail"] = str(run.error)
        traces.emit("agent.tool", _TOOL_LEVELS[run.outcome], **fields)
