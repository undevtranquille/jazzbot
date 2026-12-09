"""LLM gateway: llm.call traces, typed errors, concurrency, key hygiene (LLM mocked)."""

import asyncio
import contextlib
import io
from pathlib import Path
from typing import Any

import httpx2
import pytest
from llm_doubles import (
    ScriptedLLM,
    lines,
    no_choices,
    server_error,
    timeout,
    tool_call,
)

from jazzbot import traces
from jazzbot.llm.gateway import LLMError, LLMGateway, LLMTimeout
from jazzbot.llm.profiles import ActiveProfile, LLMSettings, load_profile

QUESTION = [{"role": "user", "content": "Who played on Kind of Blue?"}]
# Must not match the key scan of `make lint` (no provider prefix).
FAKE_KEY = "test-key-not-real"


def test_no_content_when_log_content_is_false(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    # The prod setting (GDPR): no message, no response, no tool argument.
    private = profile.model_copy(update={"log_content": False})
    llm = ScriptedLLM(tool_call("search_album"))

    asyncio.run(LLMGateway(private, mock_handler=llm).complete(QUESTION))

    raw = stream.getvalue()
    [line] = lines(stream)
    assert {"messages", "response", "tool_arguments"}.isdisjoint(line)
    assert "Kind of Blue" not in raw  # the question
    assert "Blue in Green" not in raw  # the tool's arguments
    assert line["tool_calls"] == ["search_album"]  # names stay: not content


def test_concurrent_calls_each_trace_their_own_run_id(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    gateway = LLMGateway(profile)  # one client, shared by every call
    n = 20

    async def one_run(i: int) -> None:
        # gather wraps each coroutine in a task with its own context copy:
        # setting run_id here never leaks into the other runs.
        traces.run_id.set(f"run-{i}")
        await gateway.complete([{"role": "user", "content": f"question {i}"}])

    async def main() -> None:
        await asyncio.gather(*(one_run(i) for i in range(n)))

    asyncio.run(main())

    calls = [line for line in lines(stream) if line["event"] == "llm.call"]
    assert len(calls) == n
    # Each line's run_id matches the question that run asked (the test profile
    # logs content, so the question is in the line).
    for line in calls:
        i = line["run_id"].removeprefix("run-")
        assert line["messages"] == [{"role": "user", "content": f"question {i}"}]
    assert sorted(line["run_id"] for line in calls) == sorted(
        f"run-{i}" for i in range(n)
    )


def test_timeout_raises_our_typed_error_and_is_traced(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    gateway = LLMGateway(profile, mock_handler=timeout)

    with pytest.raises(LLMTimeout):
        asyncio.run(gateway.complete(QUESTION))

    [line] = lines(stream)
    assert line["event"] == "llm.call"
    assert line["level"] == "ERROR"
    assert line["error_type"] == "APITimeoutError"


def test_provider_error_raises_llm_error_and_is_traced(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    # The test profile sets max_retries = 0: one request, one trace line.
    assert profile.max_retries == 0
    gateway = LLMGateway(profile, mock_handler=server_error)

    with pytest.raises(LLMError) as raised:
        asyncio.run(gateway.complete(QUESTION))

    # The generic path, not the timeout subclass.
    assert type(raised.value) is LLMError
    [line] = lines(stream)
    assert line["event"] == "llm.call"
    assert line["level"] == "ERROR"
    assert line["error_type"] == "InternalServerError"  # the SDK's class for a 500


def test_api_key_is_sent_but_never_traced(tmp_path: Path, stream: io.StringIO) -> None:
    # A real (non-mock) profile, built here, with a fake key in a tmp secrets dir;
    # only the transport is a double.
    (tmp_path / "provider_key").write_text(FAKE_KEY)
    config = tmp_path / "llm.toml"
    config.write_text(
        '[profiles.real]\nmock = false\nbase_url = "https://llm.invalid/v1"\n'
        'model = "m"\ntimeout = 1.0\nmax_retries = 0\nlog_content = true\n'
        'max_completion_tokens = 600\nreasoning_effort = "low"\n'
        'api_key_secret = "provider_key"\n'
    )
    real = load_profile(
        LLMSettings(
            JAZZBOT_LLM_PROFILE="real", llm_config=config, llm_secrets_dir=tmp_path
        )
    )
    seen: list[str] = []
    llm = ScriptedLLM(tool_call("search_album"))

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.headers["authorization"])
        return llm(request)

    asyncio.run(LLMGateway(real, mock_handler=handler).complete(QUESTION))

    assert seen == [f"Bearer {FAKE_KEY}"]
    # The profile's output cap reaches the request.
    [body] = llm.requests
    assert body["max_completion_tokens"] == 600
    assert body["reasoning_effort"] == "low"
    assert FAKE_KEY not in stream.getvalue()


def test_answer_without_choices_raises_llm_error_and_is_traced(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    gateway = LLMGateway(profile, mock_handler=no_choices)

    with pytest.raises(LLMError) as raised:
        asyncio.run(gateway.complete(QUESTION))

    assert type(raised.value) is LLMError  # not IndexError: the API answers 503
    [line] = lines(stream)
    assert (line["event"], line["level"]) == ("llm.call", "ERROR")
    assert line["error_type"] == "LLMError"


@pytest.mark.parametrize(
    ("handler", "status", "level"),
    [
        (None, "ok", "INFO"),  # the test profile's echo
        (server_error, "error", "ERROR"),
        (timeout, "error", "ERROR"),
        (no_choices, "error", "ERROR"),
    ],
    ids=["ok", "provider_error", "timeout", "no_choices"],
)
def test_llm_call_states_its_status(
    profile: ActiveProfile,
    stream: io.StringIO,
    handler: Any,
    status: str,
    level: str,
) -> None:
    gateway = LLMGateway(profile, mock_handler=handler)

    with contextlib.suppress(LLMError):
        asyncio.run(gateway.complete(QUESTION))

    [line] = lines(stream)
    assert (line["event"], line["status"], line["level"]) == ("llm.call", status, level)


def test_cancelled_call_is_traced_then_passed_on(
    profile: ActiveProfile, stream: io.StringIO
) -> None:
    def cancelled(request: httpx2.Request) -> httpx2.Response:
        raise asyncio.CancelledError

    gateway = LLMGateway(profile, mock_handler=cancelled)

    # Not wrapped in LLMError: a cancelled request must stop, not become a 503.
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(gateway.complete(QUESTION))

    [line] = lines(stream)
    assert (line["event"], line["status"], line["level"]) == (
        "llm.call",
        "error",
        "ERROR",
    )
    assert line["error_type"] == "CancelledError"
