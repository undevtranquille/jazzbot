"""POST /v1/chat: reply, caps, LLM failures, step limit (LLM mocked)."""

import io
from collections.abc import Callable, Iterator

import httpx2
import pytest
from fastapi.testclient import TestClient
from llm_doubles import (
    ScriptedLLM,
    final,
    lines,
    no_choices,
    server_error,
    timeout,
    tool_call,
)

from jazzbot.agent.agent import MAX_STEPS, SYSTEM_PROMPT, Agent
from jazzbot.api.auth import create_token
from jazzbot.api.chat import (
    CHARS_PER_WORD,
    MAX_USER_WORDS,
    STEP_LIMIT_REPLY,
)
from jazzbot.llm.gateway import LLMError, LLMGateway, LLMTimeout
from jazzbot.llm.profiles import ActiveProfile
from jazzbot.main import app

CHAT = "/v1/chat"

Handler = Callable[[httpx2.Request], httpx2.Response]
UseLLM = Callable[[Handler], TestClient]


def words(n: int) -> str:
    return " ".join(["swing"] * n)


@pytest.fixture
def use_llm(profile: ActiveProfile) -> Iterator[UseLLM]:
    def use(handler: Handler) -> TestClient:
        # The lifespan's agent without its tools (they need the DB), over a scripted LLM.
        # No `with`: the lifespan does not run, so no DB and no key are needed.
        app.state.agent = Agent(LLMGateway(profile, mock_handler=handler), [])
        return TestClient(app, headers={"Authorization": f"Bearer {create_token()}"})

    yield use
    del app.state.agent  # the app is module-global: leave nothing for other tests


def test_chat_returns_reply_and_conversation_id(use_llm: UseLLM) -> None:
    client = use_llm(ScriptedLLM(final("Start from the arpeggios.")))

    response = client.post(CHAT, json={"message": "All of Me?"})

    assert response.status_code == 200
    body = response.json()
    # In this order: scripts/smoke.sh reads the id from the start of the body.
    assert list(body) == ["conversation_id", "reply"]
    assert body["reply"] == "Start from the arpeggios."


def test_chat_sends_the_system_prompt_first(use_llm: UseLLM) -> None:
    llm = ScriptedLLM(final("ok"))

    use_llm(llm).post(CHAT, json={"message": "All of Me?"})

    [request] = llm.requests
    assert request["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT.read_text(encoding="utf-8")},
        {"role": "user", "content": "All of Me?"},
    ]


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(words(MAX_USER_WORDS), id="words"),
        pytest.param("x" * (MAX_USER_WORDS * CHARS_PER_WORD), id="chars"),
    ],
)
def test_chat_accepts_a_message_at_the_caps(use_llm: UseLLM, message: str) -> None:
    client = use_llm(ScriptedLLM(final("ok")))

    assert client.post(CHAT, json={"message": message}).status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({}, id="no-message"),
        pytest.param({"message": ""}, id="empty"),
        pytest.param({"message": " \n "}, id="blank"),
        pytest.param({"message": words(MAX_USER_WORDS + 1)}, id="words"),
        # One "word" with no space: only the char guard catches it.
        pytest.param(
            {"message": "x" * (MAX_USER_WORDS * CHARS_PER_WORD + 1)}, id="chars"
        ),
        pytest.param({"message": "hi", "conversation_id": "1"}, id="id-not-a-uuid"),
    ],
)
def test_chat_rejects_an_invalid_body(use_llm: UseLLM, body: dict[str, str]) -> None:
    llm = ScriptedLLM()  # nothing scripted: a rejected request must cost no call

    response = use_llm(llm).post(CHAT, json=body)

    assert response.status_code == 422
    assert llm.requests == []


def blank_answer(request: httpx2.Request) -> httpx2.Response:
    """A 200 whose answer is only whitespace: nothing to store or show."""
    return ScriptedLLM(final(" \n"))(request)


@pytest.mark.parametrize(
    ("handler", "error"),
    [
        (server_error, LLMError),
        (timeout, LLMTimeout),
        (no_choices, LLMError),
        (blank_answer, LLMError),
    ],
    ids=["LLMError", "LLMTimeout", "no_choices", "blank_answer"],
)
def test_chat_llm_failure_returns_503(
    use_llm: UseLLM,
    stream: io.StringIO,
    handler: Handler,
    error: type[LLMError],
) -> None:
    response = use_llm(handler).post(CHAT, json={"message": "hi"})

    assert response.status_code == 503
    assert response.json() == {"detail": "LLM unavailable"}  # exact: no detail leaks
    # The case really raised that error: agent.run traces its type.
    agent_run = lines(stream)[-1]
    assert agent_run["error_type"] == error.__name__


def test_chat_step_limit_returns_fixed_reply(use_llm: UseLLM) -> None:
    # This agent has no tools: each call gets "unknown tool" back and calls again.
    llm = ScriptedLLM(*[tool_call("echo_tool")] * MAX_STEPS)

    response = use_llm(llm).post(CHAT, json={"message": "hi"})

    assert response.status_code == 200
    assert response.json()["reply"] == STEP_LIMIT_REPLY
    assert len(llm.requests) == MAX_STEPS
