"""LLM gateway: the only module importing openai; callers never see an SDK type."""

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx2
import openai

from jazzbot import traces
from jazzbot.llm.profiles import ActiveProfile

Message = Mapping[str, Any]


class LLMError(Exception):
    """The LLM call failed (provider error, network, invalid answer)."""


class LLMTimeout(LLMError):
    """The LLM did not answer within the profile's timeout, retries included."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, as the model wrote it: parsing is the caller's job


@dataclass(frozen=True)
class Completion:
    content: str | None
    tool_calls: list[ToolCall]
    finish_reason: str
    tokens_in: int | None
    tokens_out: int | None


def _echo_handler(request: httpx2.Request) -> httpx2.Response:
    """Test profile's default answer: echoes the last message, deterministically."""
    body = json.loads(request.content)
    reply = f"mock: {body['messages'][-1]['content']}"
    return httpx2.Response(
        200,
        json={
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": reply},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


class LLMGateway:
    """One client for the active profile, created once at startup and reused."""

    def __init__(
        self,
        profile: ActiveProfile,
        *,
        mock_handler: Callable[[httpx2.Request], httpx2.Response] | None = None,
    ) -> None:
        self._profile = profile
        http_client = None
        if profile.mock or mock_handler is not None:
            # In process: no socket is ever opened, whatever base_url says.
            transport = httpx2.MockTransport(mock_handler or _echo_handler)
            http_client = httpx2.AsyncClient(transport=transport)
        self._client = openai.AsyncOpenAI(
            # Always a string: with None the SDK would read OPENAI_API_KEY from the
            # environment. The mock profile has no key and needs none.
            api_key=profile.api_key.get_secret_value() if profile.api_key else "mock",
            base_url=profile.base_url,
            timeout=profile.timeout,
            max_retries=profile.max_retries,
            http_client=http_client,
        )

    @property
    def log_content(self) -> bool:
        """Whether traces may carry text from or to the model (off in prod)."""
        return self._profile.log_content

    async def complete(
        self, messages: Sequence[Message], tools: Sequence[Message] | None = None
    ) -> Completion:
        """One chat completion. Emits llm.call, on success and on error."""
        start = time.perf_counter()
        try:
            response = await self._client.chat.completions.create(
                model=self._profile.model,
                # Plain dicts in the OpenAI format: the SDK's TypedDicts would
                # leak its types to every caller.
                messages=list(messages),  # type: ignore[arg-type]
                tools=list(tools) if tools else openai.omit,  # type: ignore[arg-type]
                # Unset in the profile: omitted, never sent as null. Neither value
                # can be falsy (gt=0, Literal), so `or` only replaces None.
                max_completion_tokens=(
                    self._profile.max_completion_tokens or openai.omit
                ),
                reasoning_effort=self._profile.reasoning_effort or openai.omit,
            )
        # BaseException: a cancelled call is traced too, then passed on unwrapped.
        except BaseException as exc:
            self._trace(messages, start, error=exc)
            if isinstance(exc, openai.APITimeoutError):
                raise LLMTimeout("LLM call timed out") from exc
            if isinstance(exc, openai.APIError):
                raise LLMError(f"LLM call failed: {type(exc).__name__}") from exc
            raise

        if not response.choices:
            # Not an APIError: the SDK accepts the body, which has nothing to read.
            error = LLMError("LLM answer has no choices")
            self._trace(messages, start, error=error)
            raise error
        choice = response.choices[0]
        completion = Completion(
            content=choice.message.content,
            tool_calls=[
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=call.function.arguments,
                )
                for call in choice.message.tool_calls or []
                # Custom (free-text) tools are not used: only function calls.
                if call.type == "function"
            ],
            finish_reason=choice.finish_reason,
            tokens_in=response.usage.prompt_tokens if response.usage else None,
            tokens_out=response.usage.completion_tokens if response.usage else None,
        )
        self._trace(messages, start, completion=completion)
        return completion

    def _trace(
        self,
        messages: Sequence[Message],
        start: float,
        *,
        completion: Completion | None = None,
        error: BaseException | None = None,
    ) -> None:
        tool_calls = completion.tool_calls if completion else []
        fields: dict[str, Any] = {
            "profile": self._profile.name,
            "model": self._profile.model,
            "tokens_in": completion.tokens_in if completion else None,
            "tokens_out": completion.tokens_out if completion else None,
            "latency_ms": round((time.perf_counter() - start) * 1000),
            "status": "error" if error else "ok",
            # The SDK's class name: more precise than ours (RateLimitError, ...).
            "error_type": type(error).__name__ if error else None,
            "finish_reason": completion.finish_reason if completion else None,
            "tool_calls": [call.name for call in tool_calls],  # names: never content
        }
        # GDPR: with log_content off (prod), no text from or to the model.
        if self._profile.log_content:
            fields["messages"] = list(messages)
            fields["response"] = completion.content if completion else None
            fields["tool_arguments"] = [call.arguments for call in tool_calls]
        level = logging.ERROR if error else logging.INFO
        traces.emit("llm.call", level, **fields)
