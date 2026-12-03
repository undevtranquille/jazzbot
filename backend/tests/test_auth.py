"""POST /v1/auth/token, and the token check in front of POST /v1/chat (LLM mocked)."""

import secrets
import time
from collections.abc import Iterator
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi.testclient import TestClient
from llm_doubles import ScriptedLLM, final

from jazzbot.agent import Agent
from jazzbot.llm import LLMGateway
from jazzbot.llm_config import ActiveProfile
from jazzbot.main import app

TOKEN = "/v1/auth/token"
CHAT = "/v1/chat"
BODY = {"messages": [{"role": "user", "content": "All of Me?"}]}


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
    assert response.json() == {"reply": "Start from the arpeggios."}


def forged_token() -> str:
    # Same claims and algorithm as a real token, not expired, a key of the same size:
    # only the signature is wrong.
    now = int(time.time())
    claims = {"sub": str(uuid4()), "iat": now, "exp": now + 3600}
    return jwt.encode(claims, secrets.token_bytes(32), algorithm="HS256")


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="missing"),
        pytest.param({"Authorization": "Bearer not-a-token"}, id="unreadable"),
        pytest.param({"Authorization": f"Bearer {forged_token()}"}, id="signature"),
    ],
)
def test_chat_rejects_a_bad_token(llm: ScriptedLLM, headers: dict[str, str]) -> None:
    response = TestClient(app).post(CHAT, json=BODY, headers=headers)

    # Exact body: every failure looks the same from outside.
    assert response.status_code == 401
    assert response.json() == {"detail": "Not authenticated"}
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert llm.requests == []  # a rejected request costs no LLM call
