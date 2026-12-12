"""ReAct loop over native tool calling; stateless: the caller passes all history."""

import json
import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry.trace import Span, StatusCode

from jazzbot import telemetry, traces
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
# By outcome, not by error_type: invalid_args has one (ValidationError or ToolRefusal)
# yet is only a WARNING, since the model may correct its arguments; ERROR: the tool
# failed or was cancelled.
_TOOL_LEVELS: dict[Outcome, int] = {
    "ok": logging.INFO,
    "unknown": logging.INFO,
    "invalid_args": logging.WARNING,
    "error": logging.ERROR,
}


class AgentStepLimit(Exception):
    """The model was still calling tools after MAX_STEPS turns."""


def _span(name: str, kind: OpenInferenceSpanKindValues) -> AbstractContextManager[Span]:
    # No record_exception: an exception's text may hold the user's words.
    return telemetry.tracer().start_as_current_span(
        name,
        attributes={SpanAttributes.OPENINFERENCE_SPAN_KIND: kind.value},
        record_exception=False,
        set_status_on_exception=False,
    )


@contextmanager
def _traced(
    event: str, kind: OpenInferenceSpanKindValues, fields: dict[str, Any]
) -> Iterator[Span]:
    """Run the block in a span, then log `event` with `fields` as they are then. The
    line and the span's status name the error's type only."""
    error: str | None = None
    with _span(event, kind) as span:
        try:
            yield span
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            # Inside the span: the line carries its trace_id.
            level = logging.ERROR if error else logging.INFO
            traces.emit(event, level, **fields, error_type=error)
            span.set_status(StatusCode.ERROR if error else StatusCode.OK, error)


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
        messages: list[Message] = [
            {"role": "system", "content": self._system},
            *history,
        ]
        tools_called: list[str] = []
        fields: dict[str, Any] = {
            "steps": 0,
            "tools_available": list(self._tools),
            "tools_called": tools_called,
        }
        # Token as a context manager (3.14): run_id is reset after the line is logged.
        with (
            traces.run_id.set(str(uuid4())),
            _traced("agent.run", OpenInferenceSpanKindValues.AGENT, fields) as span,
        ):
            # Phoenix groups the turns of a conversation by this id.
            if (conversation := traces.conversation_id.get()) is not None:
                span.set_attribute(SpanAttributes.SESSION_ID, conversation)
            if self._gateway.log_content and history:
                span.set_attribute(
                    SpanAttributes.INPUT_VALUE, str(history[-1]["content"])
                )
            # The traced `step` is this 0-based index; agent.run's `steps` is a count.
            for step in range(MAX_STEPS):
                fields["steps"] = step + 1
                reply = await self._step(step, messages, tools_called)
                if reply is not None:
                    if self._gateway.log_content:
                        span.set_attribute(SpanAttributes.OUTPUT_VALUE, reply)
                    return reply
            raise AgentStepLimit(f"no answer after {MAX_STEPS} steps")

    async def _step(
        self, step: int, messages: list[Message], tools_called: list[str]
    ) -> str | None:
        """One turn: the final answer, or None once the tool results are appended."""
        called: list[str] = []
        fields: dict[str, Any] = {"tools_called": called, "finish_reason": None}
        with (
            traces.step.set(step),
            _traced("agent.step", OpenInferenceSpanKindValues.CHAIN, fields),
        ):
            completion = await self._gateway.complete(messages, self._schemas)
            fields["finish_reason"] = completion.finish_reason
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
                with _span("agent.tool", OpenInferenceSpanKindValues.TOOL) as span:
                    content = await self._call_tool(call, span)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": content,
                    }
                )
            return None

    async def _call_tool(self, call: ToolCall, span: Span) -> str:
        """Run one call; every failure comes back as text for the model, never raised."""
        start = time.perf_counter()
        tool = self._tools.get(call.name)
        if tool is None:
            # The model can correct itself next turn: the content names the tool. The
            # trace does not: a model-written name may hold the user's words.
            available = ", ".join(self._tools) or "none"
            content = (
                f"Error: unknown tool '{call.name}'. Available tools: {available}."
            )
            run = ToolRun(
                ToolResult(content, is_error=True),
                "unknown",
                error_message=f"Error: unknown tool. Available tools: {available}.",
            )
        else:
            span.set_attribute(SpanAttributes.TOOL_NAME, tool.name)
            try:
                run = await call_tool(tool, call.arguments)
            except BaseException as exc:
                # Only a cancellation gets here: trace the interrupted call, go on.
                cancelled = ToolRun(ToolResult(""), "error", exc)
                self._trace_tool(span, call, cancelled, start)
                raise
        self._trace_tool(span, call, run, start)
        return run.result.content

    def _trace_tool(
        self, span: Span, call: ToolCall, run: ToolRun, start: float
    ) -> None:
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
            span.set_attribute(SpanAttributes.INPUT_VALUE, call.arguments)
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, run.result.content)
        traces.emit("agent.tool", _TOOL_LEVELS[run.outcome], **fields)
        # A JSON string: Phoenix shows metadata and filters on it.
        span.set_attribute(
            SpanAttributes.METADATA, json.dumps({"outcome": run.outcome})
        )
        if run.outcome == "ok":
            span.set_status(StatusCode.OK)
        else:
            # error_message never holds an argument value or a model-written name.
            reason = run.error_message or type(run.error).__name__
            span.set_status(StatusCode.ERROR, reason)
