"""API: route layout, startup fail-fast, /health, /ready (probe swapped out)."""

import asyncio
import re
import tomllib
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from openinference.instrumentation.openai import OpenAIInstrumentor
from opentelemetry.trace import NoOpTracer
from pydantic import ValidationError

from jazzbot import telemetry
from jazzbot.agent.agent import Agent
from jazzbot.agent.tools.contract import Tool
from jazzbot.api.health import get_database_probe, get_settings
from jazzbot.config import Settings
from jazzbot.llm.gateway import LLMGateway
from jazzbot.main import app

# Read from the file, not from the installed package: the test proves the version
# /ready reports is the one in pyproject.toml, not a stale install.
PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"
VERSION = tomllib.loads(PYPROJECT.read_text())["project"]["version"]


def use_settings(**overrides: object) -> None:
    # model_construct skips validation and reads neither env nor secret files:
    # the route only needs ready_timeout, so no password is required.
    settings = Settings.model_construct(**overrides)
    app.dependency_overrides[get_settings] = lambda: settings


def use_probe(probe: object) -> None:
    app.dependency_overrides[get_database_probe] = lambda: probe


@pytest.fixture
def client() -> Iterator[TestClient]:
    # No lifespan here (no `with`): the probe is replaced, so no engine is needed.
    use_settings()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_returns_ok() -> None:
    # No lifespan, so no engine: any DB access in /health would fail here.
    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_route_layout() -> None:
    paths = TestClient(app).get("/openapi.json").json()["paths"]

    assert set(paths) == {
        "/v1/auth/token",
        "/v1/chat",
        "/v1/conversation",
        "/health",
        "/ready",
    }


def test_startup_fails_without_llm_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    # conftest sets the profile: remove it, as a stack without it would start.
    monkeypatch.delenv("JAZZBOT_LLM_PROFILE")
    # A password, so Settings() passes and the failure can only come from the LLM.
    monkeypatch.setenv("DB_PASSWORD", "unit-test-not-a-secret")

    # `with` runs the lifespan; TestClient re-raises a startup error.
    with (
        pytest.raises(ValidationError, match="JAZZBOT_LLM_PROFILE"),
        TestClient(app),
    ):
        pass


def test_startup_without_endpoint_configures_no_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DB_PASSWORD", "unit-test-not-a-secret")  # Settings() passes
    monkeypatch.delenv("OTLP_TRACES_ENDPOINT", raising=False)

    with TestClient(app):  # runs the lifespan
        assert not OpenAIInstrumentor().is_instrumented_by_opentelemetry
        assert isinstance(telemetry.tracer(), NoOpTracer)


def test_startup_registers_analyze_chart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DB_PASSWORD", "unit-test-not-a-secret")  # Settings() passes
    names: list[str] = []

    def agent(gateway: LLMGateway, tools: Sequence[Tool]) -> Agent:
        names.extend(tool.name for tool in tools)
        return Agent(gateway, tools)

    monkeypatch.setattr("jazzbot.main.Agent", agent)
    # Runs the lifespan, which also checks Node and harmony/analyze.mjs (from backend/).
    with TestClient(app):
        assert "analyze_chart" in names


def test_startup_fails_without_system_md(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DB_PASSWORD", "unit-test-not-a-secret")  # Settings() passes
    # Only the prompt moves; matching its path rules out llm.toml's FileNotFoundError.
    missing = tmp_path / "system.md"
    monkeypatch.setattr("jazzbot.agent.agent.SYSTEM_PROMPT", missing)

    with (
        pytest.raises(FileNotFoundError, match=re.escape(str(missing))),
        TestClient(app),
    ):
        pass


def test_ready_when_probe_succeeds(client: TestClient) -> None:
    async def ok() -> None:
        return None

    use_probe(ok)

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "version": VERSION,
        "commit": "unknown",
    }


def test_unavailable_when_probe_raises(client: TestClient) -> None:
    async def broken() -> None:
        raise OSError("connection to 10.0.0.5 failed for user jazzbot")

    use_probe(broken)

    response = client.get("/ready")

    # Exact body: no error detail can leak through it.
    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "version": VERSION,
        "commit": "unknown",
    }


def test_unavailable_when_probe_exceeds_timeout(client: TestClient) -> None:
    # Without the timeout the probe would finish after 1 s and /ready would be 200.
    async def hangs() -> None:
        await asyncio.sleep(1)

    use_probe(hangs)
    use_settings(ready_timeout=0.05)

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "version": VERSION,
        "commit": "unknown",
    }


def test_ready_reports_the_commit_from_settings(client: TestClient) -> None:
    async def ok() -> None:
        return None

    use_probe(ok)
    use_settings(git_sha="0123456789ab")

    assert client.get("/ready").json()["commit"] == "0123456789ab"
