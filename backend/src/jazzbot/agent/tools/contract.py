"""Tool contract, shaped like MCP's: a validated input, a JSON output, a text result."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

# Seconds per call. asyncio can only cut an await: a blocking call inside a tool
# holds the event loop past this limit, so tools must be truly async.
TOOL_TIMEOUT = 10.0

Outcome = Literal["ok", "invalid_args", "error", "unknown"]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    # Every output the tool may return: anything else is a bug, reported as an error.
    output_models: tuple[type[BaseModel], ...]
    # Gets the validated input, returns the output: knows nothing of the LLM.
    fn: Callable[[Any], Awaitable[BaseModel]]


class ToolRefusal(Exception):
    """Raised by a tool for a call it refuses for a stated cause the model can fix.

    `reason` is a short stable code; `message` tells the model what to do next.
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


@dataclass(frozen=True)
class ToolResult:
    """MCP's CallToolResult, text only: what the model reads."""

    content: str
    is_error: bool = False


@dataclass(frozen=True)
class ToolRun:
    """One call: the result for the model, and what the trace needs."""

    result: ToolResult
    outcome: Outcome
    # BaseException: the agent also records a cancelled call.
    error: BaseException | None = None
    error_message: str | None = None  # traced: never an argument value or key name


def input_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The JSON Schema sent to the LLM: Pydantic's, without titles."""
    schema = model.model_json_schema()
    # A nested model becomes $defs + $ref, which not every OpenAI-compatible API
    # accepts. No tool needs one yet, so refuse it instead of flattening.
    if "$defs" in schema:
        raise ValueError(f"{model.__name__}: nested models are not supported")
    return _without_titles(schema)


def _without_titles(schema: dict[str, Any]) -> dict[str, Any]:
    # Pydantic adds a "title" to the model and to each field: noise for the model.
    result: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "title":
            continue
        if key == "properties":
            # Keys here are field names: a field may well be called "title".
            result[key] = {name: _without_titles(sub) for name, sub in value.items()}
        elif isinstance(value, dict):
            result[key] = _without_titles(value)
        elif isinstance(value, list):
            result[key] = [
                _without_titles(v) if isinstance(v, dict) else v for v in value
            ]
        else:
            result[key] = value
    return result


def _summary(exc: ValidationError, *, keys: bool) -> str:
    # Location and reason of each error, never the input: it may be user content.
    # An unknown key's name is written by the model, so it may hold the user's words
    # too: the model gets it back to fix its call (keys=True), the trace does not.
    parts = []
    for error in exc.errors(include_url=False):
        loc = error["loc"]
        if not keys and error["type"] == "extra_forbidden":
            loc = loc[:-1]
        parts.append(f"{'.'.join(map(str, loc)) or 'arguments'}: {error['msg']}")
    return "; ".join(parts)


async def call_tool(tool: Tool, arguments: str) -> ToolRun:
    """Validate the model's raw arguments, then run the tool. Never raises Exception."""
    try:
        # One call covers broken JSON, a non-object, a missing field and a wrong type.
        args = tool.input_model.model_validate_json(arguments)
    except ValidationError as exc:
        content = (
            f"Error: invalid arguments for '{tool.name}': {_summary(exc, keys=True)}."
            " Fix the arguments and call the tool again."
        )
        return ToolRun(
            ToolResult(content, is_error=True),
            "invalid_args",
            exc,
            _summary(exc, keys=False),
        )
    try:
        async with asyncio.timeout(TOOL_TIMEOUT):
            output = await tool.fn(args)
        if not isinstance(output, tool.output_models):
            expected = ", ".join(m.__name__ for m in tool.output_models)
            raise TypeError(f"returned {type(output).__name__}, not one of {expected}")
    except ToolRefusal as exc:
        content = json.dumps(
            {"status": "invalid_args", "reason": exc.reason, "message": exc.message}
        )
        # The trace gets the code only: the message may repeat an argument value.
        return ToolRun(
            ToolResult(content, is_error=True), "invalid_args", exc, exc.reason
        )
    # Exception only: CancelledError is a BaseException, so a cancelled request
    # still stops instead of becoming a tool error.
    except Exception as exc:  # noqa: BLE001
        content = f"Error: tool '{tool.name}' failed. Do not retry; tell the user."
        return ToolRun(ToolResult(content, is_error=True), "error", exc, content)
    return ToolRun(ToolResult(output.model_dump_json()), "ok")
