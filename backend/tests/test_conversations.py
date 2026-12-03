"""The server-side conversation: memory rules, its two routes, its logs (LLM mocked)."""

import io
from collections.abc import Callable, Iterator
from uuid import UUID, uuid4

import httpx2
import jwt
import pytest
from conftest import Clock
from fastapi import HTTPException
from fastapi.testclient import TestClient
from llm_doubles import ScriptedLLM, final, lines, server_error, tool_call

from jazzbot.agent.agent import MAX_STEPS, Agent
from jazzbot.agent.conversations import (
    IDLE_SECONDS,
    MAX_CONVERSATIONS,
    MAX_USER_MESSAGES,
)
from jazzbot.api.auth import create_token
from jazzbot.api.chat import MAX_REPLY_CHARS, STEP_LIMIT_REPLY
from jazzbot.llm.gateway import LLMGateway
from jazzbot.llm.profiles import ActiveProfile
from jazzbot.main import app

CHAT = "/v1/chat"
CONVERSATION = "/v1/conversation"

Handler = Callable[[httpx2.Request], httpx2.Response]
UseLLM = Callable[[Handler], None]


@pytest.fixture
def use_llm(profile: ActiveProfile) -> UseLLM:
    def use(handler: Handler) -> None:
        app.state.agent = Agent(LLMGateway(profile, mock_handler=handler), [])

    return use


@pytest.fixture(autouse=True)
def echo_llm(profile: ActiveProfile) -> Iterator[None]:
    # The default LLM here answers "mock: <question>"; a test may replace it.
    app.state.agent = Agent(LLMGateway(profile), [])
    yield
    del app.state.agent  # the app is module-global: leave nothing for other tests


def guest() -> TestClient:
    return TestClient(app, headers={"Authorization": f"Bearer {create_token()}"})


def send(
    client: TestClient, message: str, conversation_id: str | None = None
) -> httpx2.Response:
    body = {"message": message, "conversation_id": conversation_id}
    return client.post(CHAT, json=body)


def start(client: TestClient, message: str = "Q1") -> str:
    response = send(client, message)
    assert response.status_code == 200
    conversation_id: str = response.json()["conversation_id"]
    return conversation_id


def stored(client: TestClient) -> list[str]:
    """The texts the API keeps for this guest; [] when there is no conversation."""
    response = client.get(CONVERSATION)
    if response.status_code == 404:
        return []
    return [message["content"] for message in response.json()["messages"]]


def during_send(use_llm: UseLLM, action: Callable[[], object]) -> None:
    """Run `action` once, while the next send waits for the LLM."""
    actions = [action]

    def handler(request: httpx2.Request) -> httpx2.Response:
        if actions:
            actions.pop()()
        return ScriptedLLM(final("late"))(request)

    use_llm(handler)


# The conversation


def test_llm_receives_the_history_without_the_client_sending_it(
    use_llm: UseLLM,
) -> None:
    llm = ScriptedLLM(final("R1"), final("R2"), final("R3"))
    use_llm(llm)
    client = guest()

    conversation_id = start(client, "Q1")
    send(client, "Q2", conversation_id)
    send(client, "Q3", conversation_id)

    texts = [message["content"] for message in llm.requests[-1]["messages"][1:]]
    assert texts == ["Q1", "R1", "Q2", "R2", "Q3"]


def test_get_returns_the_id_and_the_messages() -> None:
    client = guest()
    conversation_id = start(client)

    assert UUID(conversation_id).version == 4
    assert client.get(CONVERSATION).json() == {
        "conversation_id": conversation_id,
        "messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "mock: Q1"},
        ],
    }


def test_post_without_id_replaces_the_conversation() -> None:
    client = guest()
    old = start(client, "old")

    start(client, "new")

    assert stored(client) == ["new", "mock: new"]
    assert send(client, "Q2", old).status_code == 404


@pytest.mark.parametrize("known", [True, False], ids=["other-guest", "unknown"])
def test_an_id_that_is_not_the_guests_own_is_404(known: bool) -> None:
    owner, other = guest(), guest()
    conversation_id = start(owner)
    start(other, "mine")

    response = send(other, "Q2", conversation_id if known else str(uuid4()))

    # Exact body: an existing id and an unknown one look the same from outside.
    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found"}
    assert stored(owner) == ["Q1", "mock: Q1"]
    assert stored(other) == ["mine", "mock: mine"]


def test_get_and_delete_touch_only_the_guests_own_conversation() -> None:
    owner, other = guest(), guest()
    start(owner)

    assert other.get(CONVERSATION).status_code == 404
    # 204 even though there is nothing to delete.
    assert other.delete(CONVERSATION).status_code == 204
    assert stored(owner) == ["Q1", "mock: Q1"]

    assert owner.delete(CONVERSATION).status_code == 204
    assert owner.get(CONVERSATION).status_code == 404


# Limits


def test_tenth_message_is_accepted_and_eleventh_refused(use_llm: UseLLM) -> None:
    llm = ScriptedLLM(*[final("ok")] * MAX_USER_MESSAGES)
    use_llm(llm)
    client = guest()
    conversation_id = start(client)

    codes = [
        send(client, "next", conversation_id).status_code
        for _ in range(MAX_USER_MESSAGES)
    ]

    assert MAX_USER_MESSAGES == 10
    assert codes == [200] * 9 + [403]
    assert len(llm.requests) == 10  # the refused one cost no call


@pytest.mark.parametrize("read", [True, False], ids=["GET", "POST"])
def test_idle_conversation_expires(clock: Clock, read: bool) -> None:
    client = guest()
    conversation_id = start(client)
    clock.now += IDLE_SECONDS

    if read:
        response = client.get(CONVERSATION)
    else:
        response = send(client, "Q2", conversation_id)

    assert response.status_code == 404


@pytest.mark.parametrize("read", [True, False], ids=["GET", "POST"])
def test_activity_postpones_the_expiry(clock: Clock, read: bool) -> None:
    client = guest()
    conversation_id = start(client)
    clock.now += IDLE_SECONDS - 1
    if read:
        client.get(CONVERSATION)
    else:
        send(client, "Q2", conversation_id)
    clock.now += IDLE_SECONDS - 1

    assert client.get(CONVERSATION).status_code == 200


def test_another_guests_post_erases_expired_conversations(
    clock: Clock, stream: io.StringIO
) -> None:
    conversation_id = start(guest())
    clock.now += IDLE_SECONDS

    start(guest())

    [deleted] = [e for e in lines(stream) if e["event"] == "conversation.deleted"]
    assert deleted["conversation_id"] == conversation_id


def test_one_conversation_too_many_evicts_the_longest_idle(clock: Clock) -> None:
    guests = [guest() for _ in range(MAX_CONVERSATIONS)]
    for client in guests:
        start(client)
        clock.now += 1
    stored(guests[0])  # read: guests[1] is now the longest idle

    start(guest())

    assert MAX_CONVERSATIONS == 20
    assert [bool(stored(c)) for c in guests] == [True, False] + [True] * 18


def test_a_conversation_being_sent_is_not_the_first_evicted(
    clock: Clock, use_llm: UseLLM
) -> None:
    guests = [guest() for _ in range(MAX_CONVERSATIONS)]
    ids = []
    for client in guests:
        ids.append(start(client))
        clock.now += 1
    during_send(use_llm, lambda: start(guest()))

    response = send(guests[0], "Q2", ids[0])  # the longest idle until this send

    assert response.status_code == 200
    assert [bool(stored(c)) for c in guests] == [True, False] + [True] * 18


# The LLM's answer


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(server_error, id="error"),
        # The model wrote nothing: an answer the page could not show.
        pytest.param(ScriptedLLM(final(" ")), id="empty-reply"),
    ],
)
def test_llm_failure_stores_nothing_and_allows_a_retry(
    use_llm: UseLLM, failure: Handler
) -> None:
    client = guest()
    conversation_id = start(client)
    use_llm(failure)

    assert send(client, "Q2", conversation_id).status_code == 503
    assert stored(client) == ["Q1", "mock: Q1"]

    use_llm(ScriptedLLM(final("R2")))
    assert send(client, "Q2", conversation_id).status_code == 200


def test_llm_failure_on_the_first_message_starts_no_conversation(
    use_llm: UseLLM,
) -> None:
    use_llm(server_error)
    client = guest()

    send(client, "Q1")

    assert client.get(CONVERSATION).status_code == 404


def test_step_limit_reply_is_stored(use_llm: UseLLM) -> None:
    # No tools in prod: each call gets "unknown tool" back and calls again.
    use_llm(ScriptedLLM(*[tool_call("echo_tool")] * MAX_STEPS))
    client = guest()

    start(client)

    assert stored(client) == ["Q1", STEP_LIMIT_REPLY]


def test_long_reply_is_cut(use_llm: UseLLM) -> None:
    use_llm(ScriptedLLM(final("x" * (MAX_REPLY_CHARS + 1))))
    client = guest()

    reply = send(client, "Q1").json()["reply"]

    assert MAX_REPLY_CHARS == 5000
    assert reply == "x" * MAX_REPLY_CHARS
    assert stored(client) == ["Q1", reply]


# Requests during a send


@pytest.mark.parametrize("with_id", [True, False], ids=["with-id", "without-id"])
def test_second_send_at_the_same_time_is_409(use_llm: UseLLM, with_id: bool) -> None:
    client = guest()
    conversation_id = start(client)
    second: list[httpx2.Response] = []
    second_id = conversation_id if with_id else None
    during_send(use_llm, lambda: second.append(send(client, "second", second_id)))

    first = send(client, "Q2", conversation_id)

    assert second[0].status_code == 409
    assert first.status_code == 200
    assert stored(client) == ["Q1", "mock: Q1", "Q2", "late"]


@pytest.mark.parametrize("first_message", [True, False], ids=["first", "next"])
def test_delete_during_a_send_stores_nothing(
    use_llm: UseLLM, first_message: bool
) -> None:
    client = guest()
    conversation_id = None if first_message else start(client)
    during_send(use_llm, lambda: client.delete(CONVERSATION))

    response = send(client, "Q2", conversation_id)

    assert response.status_code == 404
    assert client.get(CONVERSATION).status_code == 404


def test_after_a_delete_the_old_send_does_not_touch_the_new_conversation(
    use_llm: UseLLM,
) -> None:
    client = guest()
    new: list[httpx2.Response] = []

    def delete_then_send() -> None:
        client.delete(CONVERSATION)
        new.append(send(client, "new"))

    during_send(use_llm, delete_then_send)

    old = send(client, "old")

    assert old.status_code == 404
    assert new[0].status_code == 200
    assert stored(client) == ["new", "late"]


def test_after_a_delete_the_old_send_does_not_unblock_the_new_one() -> None:
    # The memory is driven directly: the old send must end while the new one still
    # waits, and nested HTTP calls end in the opposite order.
    conversations = app.state.conversations
    old = conversations.begin("guest", None)
    conversations.delete("guest")
    new = conversations.begin("guest", None)

    conversations.end(old)

    with pytest.raises(HTTPException) as raised:
        conversations.begin("guest", None)
    assert raised.value.status_code == 409
    conversations.end(new)
    conversations.begin("guest", None)  # released by its own end: no error


# HTTP and logs


@pytest.mark.parametrize(
    ("method", "path"),
    [
        (method, path)
        for path, allowed in [
            ("/v1/auth/token", {"POST"}),
            (CHAT, {"POST"}),
            (CONVERSATION, {"GET", "DELETE"}),
        ]
        for method in ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
        if method not in allowed
    ],
)
def test_other_methods_are_405(method: str, path: str) -> None:
    assert guest().request(method, path).status_code == 405


@pytest.mark.parametrize(
    ("method", "path", "status"),
    [
        ("POST", "/v1/auth/token", 200),
        ("POST", CHAT, 200),
        ("GET", CONVERSATION, 404),  # errors too must not be cached
        ("DELETE", CONVERSATION, 204),
    ],
)
def test_responses_are_not_cached(method: str, path: str, status: int) -> None:
    response = guest().request(method, path, json={"message": "Q1"})

    assert response.status_code == status
    assert response.headers["Cache-Control"] == "no-store"


def test_events_name_the_guest_and_the_conversation(stream: io.StringIO) -> None:
    client = guest()
    token = client.headers["Authorization"].removeprefix("Bearer ")
    sub = jwt.decode(token, options={"verify_signature": False})["sub"]
    conversation_id = start(client)
    client.delete(CONVERSATION)

    events = [e for e in lines(stream) if e["event"].startswith("conversation.")]
    assert [(e["event"], e["sub"], e["conversation_id"]) for e in events] == [
        ("conversation.created", sub, conversation_id),
        ("conversation.deleted", sub, conversation_id),
    ]


def test_llm_traces_carry_the_conversation_id(stream: io.StringIO) -> None:
    conversation_id = start(guest())

    traced = {
        e["event"]: e["conversation_id"]
        for e in lines(stream)
        if e["event"] in {"llm.call", "agent.step", "agent.run"}
    }
    assert traced == dict.fromkeys(
        ["llm.call", "agent.step", "agent.run"], conversation_id
    )


def test_logs_hold_neither_the_token_nor_message_text(
    stream: io.StringIO, profile: ActiveProfile
) -> None:
    # log_content off, as in prod: the LLM traces are then under the same rule.
    quiet = profile.model_copy(update={"log_content": False})
    llm = ScriptedLLM(final("secret reply"))
    app.state.agent = Agent(LLMGateway(quiet, mock_handler=llm), [])
    client = guest()

    start(client, "secret question")
    client.delete(CONVERSATION)

    logs = stream.getvalue()
    assert "conversation.created" in logs
    assert "secret" not in logs
    assert client.headers["Authorization"].removeprefix("Bearer ") not in logs
