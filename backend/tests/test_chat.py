"""POST /v1/chat: reply, history, caps, LLM failures, step limit (LLM mocked)."""

import io
from collections.abc import Callable, Iterator

import httpx2
import pytest
from fastapi.testclient import TestClient
from llm_doubles import ScriptedLLM, final, lines, server_error, timeout, tool_call

from jazzbot.agent import MAX_STEPS, SYSTEM_PROMPT, Agent
from jazzbot.auth import create_token
from jazzbot.chat import (
    CHARS_PER_WORD,
    MAX_ASSISTANT_WORDS,
    MAX_MESSAGES,
    MAX_USER_WORDS,
    STEP_LIMIT_REPLY,
)
from jazzbot.llm import LLMError, LLMGateway, LLMTimeout
from jazzbot.llm_config import ActiveProfile
from jazzbot.main import app

CHAT = "/v1/chat"

Handler = Callable[[httpx2.Request], httpx2.Response]
UseLLM = Callable[[Handler], TestClient]


def user(content: str) -> dict[str, str]:
    return {"role": "user", "content": content}


def assistant(content: str) -> dict[str, str]:
    return {"role": "assistant", "content": content}


def words(n: int) -> str:
    return " ".join(["swing"] * n)


@pytest.fixture
def use_llm(profile: ActiveProfile) -> Iterator[UseLLM]:
    def use(handler: Handler) -> TestClient:
        # What the lifespan builds (prod's tools: none), over a scripted LLM.
        # No `with`: the lifespan does not run, so no DB and no key are needed.
        app.state.agent = Agent(LLMGateway(profile, mock_handler=handler), [])
        return TestClient(app, headers={"Authorization": f"Bearer {create_token()}"})

    yield use
    del app.state.agent  # the app is module-global: leave nothing for other tests


def test_chat_returns_reply(use_llm: UseLLM) -> None:
    client = use_llm(ScriptedLLM(final("Start from the arpeggios.")))

    response = client.post(CHAT, json={"messages": [user("All of Me?")]})

    assert response.status_code == 200
    assert response.json() == {"reply": "Start from the arpeggios."}


def test_chat_sends_full_history_to_llm(use_llm: UseLLM) -> None:
    llm = ScriptedLLM(final("Same idea over the bridge."))
    history = [
        user("All of Me?"),
        assistant("Start from the arpeggios."),
        user("And over the bridge?"),
    ]

    use_llm(llm).post(CHAT, json={"messages": history})

    [request] = llm.requests
    system, *rest = request["messages"]
    assert system == {
        "role": "system",
        "content": SYSTEM_PROMPT.read_text(encoding="utf-8"),
    }
    assert rest == history


def test_chat_accepts_history_at_the_caps(use_llm: UseLLM) -> None:
    # Each value sits exactly on its cap: a cap one step lower fails this test, one
    # step higher fails test_chat_rejects_invalid_history.
    at_caps = [
        user(words(MAX_USER_WORDS)),
        assistant(words(MAX_ASSISTANT_WORDS)),
        user("x" * (MAX_USER_WORDS * CHARS_PER_WORD)),  # char guard, user
        assistant("x" * (MAX_ASSISTANT_WORDS * CHARS_PER_WORD)),  # char guard
    ]
    history = at_caps + [user("hi")] * (MAX_MESSAGES - len(at_caps))  # ends on user
    llm = ScriptedLLM(final("ok"))

    response = use_llm(llm).post(CHAT, json={"messages": history})

    assert response.status_code == 200
    assert len(llm.requests[0]["messages"]) == 1 + MAX_MESSAGES  # system + history


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([], id="empty"),
        pytest.param([{"role": "system", "content": "x"}, user("hi")], id="system"),
        pytest.param([{"role": "tool", "content": "x"}, user("hi")], id="tool"),
        pytest.param([user("hi"), assistant("hello")], id="last-is-assistant"),
        pytest.param([user("hi")] * (MAX_MESSAGES + 1), id="too-many-messages"),
        pytest.param([user(words(MAX_USER_WORDS + 1))], id="user-words"),
        # One "word" with no space: only the char guard catches it.
        pytest.param(
            [user("x" * (MAX_USER_WORDS * CHARS_PER_WORD + 1))], id="user-chars"
        ),
        pytest.param(
            [user("hi"), assistant(words(MAX_ASSISTANT_WORDS + 1)), user("hi")],
            id="assistant-words",
        ),
        pytest.param(
            [
                user("hi"),
                assistant("x" * (MAX_ASSISTANT_WORDS * CHARS_PER_WORD + 1)),
                user("hi"),
            ],
            id="assistant-chars",
        ),
    ],
)
def test_chat_rejects_invalid_history(
    use_llm: UseLLM, messages: list[dict[str, str]]
) -> None:
    llm = ScriptedLLM()  # nothing scripted: a rejected request must cost no call

    response = use_llm(llm).post(CHAT, json={"messages": messages})

    assert response.status_code == 422
    assert llm.requests == []


@pytest.mark.parametrize(
    ("handler", "error"),
    [(server_error, LLMError), (timeout, LLMTimeout)],
    ids=["LLMError", "LLMTimeout"],
)
def test_chat_llm_failure_returns_503(
    use_llm: UseLLM,
    stream: io.StringIO,
    handler: Handler,
    error: type[LLMError],
) -> None:
    response = use_llm(handler).post(CHAT, json={"messages": [user("hi")]})

    assert response.status_code == 503
    assert response.json() == {"detail": "LLM unavailable"}  # exact: no detail leaks
    # The case really raised that error: agent.run traces its type.
    agent_run = lines(stream)[-1]
    assert agent_run["error_type"] == error.__name__


def test_chat_step_limit_returns_fixed_reply(use_llm: UseLLM) -> None:
    # No tools in prod: each call gets "unknown tool" back and calls again.
    llm = ScriptedLLM(*[tool_call("echo_tool")] * MAX_STEPS)

    response = use_llm(llm).post(CHAT, json={"messages": [user("hi")]})

    assert response.status_code == 200
    assert response.json() == {"reply": STEP_LIMIT_REPLY}
    assert len(llm.requests) == MAX_STEPS
