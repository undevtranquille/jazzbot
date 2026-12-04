"""LLM doubles and trace reader: a plain module, on sys.path via tests/."""

import io
import json
from typing import Any

import httpx2


def tool_calls(*calls: tuple[str, str]) -> dict[str, Any]:
    """One assistant message calling each (name, arguments) in order: ids call-1, ...

    `arguments` is the raw text the model writes, so it can be broken on purpose.
    """
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": f"call-{i}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
            for i, (name, arguments) in enumerate(calls, start=1)
        ],
    }


def tool_call(name: str) -> dict[str, Any]:
    return tool_calls((name, '{"text": "Blue in Green"}'))


def final(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


class ScriptedLLM:
    """Mock transport: one scripted assistant message per request, in order."""

    def __init__(self, *messages: dict[str, Any]) -> None:
        self._messages = list(messages)
        self.requests: list[dict[str, Any]] = []  # each request body, as sent

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        message = self._messages.pop(0)
        finish_reason = "tool_calls" if "tool_calls" in message else "stop"
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 0,
                "model": "mock-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": finish_reason,
                        "message": message,
                    }
                ],
            },
        )


def server_error(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(500, json={"error": {"message": "upstream down"}})


def no_choices(request: httpx2.Request) -> httpx2.Response:
    """A 200 whose body has no choice: an answer we cannot use."""
    return httpx2.Response(
        200,
        json={
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 0,
            "model": "mock-model",
            "choices": [],
        },
    )


def timeout(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("simulated", request=request)


def lines(stream: io.StringIO) -> list[dict[str, Any]]:
    """The trace lines written to `stream`, parsed."""
    return [json.loads(line) for line in stream.getvalue().splitlines()]
