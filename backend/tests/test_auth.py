"""POST /v1/auth/token, and the token check on the other routes (LLM mocked)."""

import io
import secrets
import time
from collections.abc import Iterator
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi.testclient import TestClient
from llm_doubles import ScriptedLLM, final, lines

from jazzbot.agent.agent import Agent
from jazzbot.api.auth import _KEY
from jazzbot.llm.gateway import LLMGateway
from jazzbot.llm.profiles import ActiveProfile
from jazzbot.main import app

TOKEN = "/v1/auth/token"
CHAT = "/v1/chat"
BODY = {"message": "All of Me?"}


@pytest.fixture
def llm(profile: ActiveProfile) -> Iterator[ScriptedLLM]:
    scripted = ScriptedLLM(final("Start from the arpeggios."))
    app.state.agent = Agent(LLMGateway(profile, mock_handler=scripted), [])
    yield scripted
    del app.state.agent  # the app is module-global: leave nothing for other tests


def test_token_route_returns_a_one_hour_bearer_token() -> None:
    response = TestClient(app).post(TOKEN)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"access_token", "token_type", "expires_in"}
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 3600
    # Only the claims are read here: the chat test proves the signature is accepted.
    claims = jwt.decode(body["access_token"], options={"verify_signature": False})
    assert set(claims) == {"sub", "iat", "exp"}
    assert UUID(claims["sub"]).version == 4
    assert claims["exp"] - claims["iat"] == 3600


def test_chat_accepts_a_token_from_the_route(llm: ScriptedLLM) -> None:
    client = TestClient(app)
    token = client.post(TOKEN).json()["access_token"]

    response = client.post(
        CHAT, json=BODY, headers={"Authorization": f"Bearer {token}"}
    )

    assert response.status_code == 200
    assert response.json()["reply"] == "Start from the arpeggios."


def make_token(key: bytes, age: int = 0) -> str:
    # The claims and algorithm of a real token issued `age` seconds ago.
    issued = int(time.time()) - age
    claims = {"sub": str(uuid4()), "iat": issued, "exp": issued + 3600}
    return jwt.encode(claims, key, algorithm="HS256")


EXPIRED = make_token(_KEY, age=3601)
# Not expired, a key of the same size: only the signature is wrong.
FORGED = make_token(secrets.token_bytes(32))


@pytest.mark.parametrize(
    ("method", "path"),
    [("POST", CHAT), ("GET", "/v1/conversation"), ("DELETE", "/v1/conversation")],
)
@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="missing"),
        pytest.param({"Authorization": "Bearer not-a-token"}, id="unreadable"),
        pytest.param({"Authorization": f"Bearer {FORGED}"}, id="signature"),
        pytest.param({"Authorization": f"Bearer {EXPIRED}"}, id="expired"),
    ],
)
def test_a_bad_token_is_rejected(
    llm: ScriptedLLM, headers: dict[str, str], method: str, path: str
) -> None:
    response = TestClient(app).request(method, path, json=BODY, headers=headers)

    # Exact body: every failure looks the same from outside.
    assert response.status_code == 401
    assert response.json() == {"detail": "Not authenticated"}
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert llm.requests == []  # a rejected request costs no LLM call


def test_token_creation_is_logged_without_the_token(stream: io.StringIO) -> None:
    token = TestClient(app).post(TOKEN).json()["access_token"]

    [event] = lines(stream)
    claims = jwt.decode(token, options={"verify_signature": False})
    assert (event["event"], event["sub"]) == ("token.created", claims["sub"])
    assert token not in stream.getvalue()


@pytest.mark.parametrize(
    ("headers", "reason"),
    [
        pytest.param({}, "missing", id="missing"),
        pytest.param(
            {"Authorization": f"Bearer {EXPIRED}"},
            "ExpiredSignatureError",
            id="expired",
        ),
    ],
)
def test_token_refusal_is_logged_with_its_reason_only(
    stream: io.StringIO, headers: dict[str, str], reason: str
) -> None:
    TestClient(app).get("/v1/conversation", headers=headers)

    [event] = lines(stream)
    assert (event["event"], event["reason"]) == ("token.refused", reason)
    assert "sub" not in event  # not verified, so not logged
    assert EXPIRED not in stream.getvalue()
