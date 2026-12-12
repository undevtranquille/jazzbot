"""get_chart against the database, and find_tune then get_chart through /v1/chat.

The chart, its title and composers are invented. The module loads one row into a scratch
database.
"""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from chart_doubles import ANNOTATED, STRIPPED
from fastapi.testclient import TestClient
from llm_doubles import ScriptedLLM, final, tool_calls
from sqlalchemy import Engine, create_engine, insert, text
from sqlalchemy.pool import NullPool

from jazzbot.agent.agent import Agent
from jazzbot.agent.tools.contract import ToolRun, call_tool
from jazzbot.agent.tools.find_tune import build_find_tune
from jazzbot.agent.tools.get_chart import build_get_chart
from jazzbot.agent.tools.transpose_chart import build_transpose_chart
from jazzbot.api.auth import create_token
from jazzbot.charts.models import JazzSheet
from jazzbot.config import Settings
from jazzbot.db import create_engine_from_settings
from jazzbot.llm.gateway import LLMGateway
from jazzbot.llm.profiles import ActiveProfile
from jazzbot.main import app

pytestmark = pytest.mark.integration

ALEMBIC_INI = Path(__file__).parents[1] / "alembic.ini"
SCRATCH_DB = "jazzbot_get_chart_test"
FAILED = "Error: tool 'get_chart' failed. Do not retry; tell the user."

FOUND = {
    "status": "found",
    "chart_id": 1,
    "title": "Aaaa Bbbb",
    "composers": "Cccc, D.; Eeee, F.",
    "year": 1999,
    "tonality": "Ebm",
    "time_signature": "3/4",
    "source": "Test Source",
    "license": "Invented",
    "humdrum": STRIPPED,
}


@pytest.fixture(scope="module")
def engine() -> Iterator[Engine]:
    # CREATE/DROP DATABASE cannot run inside a transaction: autocommit.
    admin = create_engine(
        Settings().database_url, isolation_level="AUTOCOMMIT", poolclass=NullPool
    )
    with admin.connect() as conn:
        conn.execute(text(f"DROP DATABASE IF EXISTS {SCRATCH_DB} WITH (FORCE)"))
        conn.execute(text(f"CREATE DATABASE {SCRATCH_DB}"))
    # Alembic, the tool and the lifespan all read Settings: DB_NAME points them here.
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DB_NAME", SCRATCH_DB)
        command.upgrade(Config(str(ALEMBIC_INI)), "head")
        scratch = create_engine(Settings().database_url, poolclass=NullPool)
        with scratch.begin() as conn:
            conn.execute(
                insert(JazzSheet).values(
                    title="Aaaa Bbbb",
                    composers="Cccc, D.; Eeee, F.",
                    year=1999,
                    tonality="Ebm",
                    time_signature="3/4",
                    source="Test Source",
                    license="Invented",
                    humdrum=ANNOTATED,
                )
            )
        yield scratch
        scratch.dispose()
    with admin.connect() as conn:
        conn.execute(text(f"DROP DATABASE {SCRATCH_DB} WITH (FORCE)"))
    admin.dispose()


def get_chart(chart_id: int) -> ToolRun:
    """One call through the tool contract, as the agent makes it."""

    async def run() -> ToolRun:
        async_engine = create_engine_from_settings(Settings())
        try:
            return await call_tool(
                build_get_chart(async_engine), json.dumps({"chart_id": chart_id})
            )
        finally:
            await async_engine.dispose()

    return asyncio.run(run())


def test_found(engine: Engine) -> None:
    tool_run = get_chart(1)

    assert not tool_run.result.is_error
    assert json.loads(tool_run.result.content) == FOUND


@pytest.mark.parametrize("chart_id", [2, 2**63], ids=["unused", "beyond_bigint"])
def test_not_found(engine: Engine, chart_id: int) -> None:
    tool_run = get_chart(chart_id)

    assert not tool_run.result.is_error
    assert json.loads(tool_run.result.content) == {
        "status": "not_found",
        "chart_id": chart_id,
    }


def test_transpose_chart_reads_the_stored_chart(engine: Engine) -> None:
    """transpose_chart loads the row through get_chart's query, then transposes it."""

    async def run() -> ToolRun:
        async_engine = create_engine_from_settings(Settings())
        try:
            arguments = {"chart_id": 1, "source_key": "Ebm", "target_key": "Em"}
            return await call_tool(
                build_transpose_chart(async_engine), json.dumps(arguments)
            )
        finally:
            await async_engine.dispose()

    tool_run = asyncio.run(run())

    assert not tool_run.result.is_error
    body = json.loads(tool_run.result.content)
    assert {k: body[k] for k in body if k != "humdrum"} == {
        k: v for k, v in FOUND.items() if k != "humdrum"
    } | {"tonality": "Em"}
    assert "*e:" in body["humdrum"].split("\n")


def chat(profile: ActiveProfile, llm: ScriptedLLM) -> dict[str, Any]:
    """POST /v1/chat through the real lifespan, with both tools over a scripted LLM."""
    with TestClient(app) as client:
        app.state.agent = Agent(
            LLMGateway(profile, mock_handler=llm),
            [build_find_tune(app.state.engine), build_get_chart(app.state.engine)],
        )
        response = client.post(
            "/v1/chat",
            json={"message": "Show me a chart"},
            headers={"Authorization": f"Bearer {create_token()}"},
        )
    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    return body


def tool_message(llm: ScriptedLLM, request: int) -> str:
    """The tool result the model reads in request `request` (0-based)."""
    content: str = llm.requests[request]["messages"][-1]["content"]
    return content


def test_chat_find_tune_then_get_chart(engine: Engine, profile: ActiveProfile) -> None:
    llm = ScriptedLLM(
        tool_calls(("find_tune", '{"title": "Aaaa Bbbb"}')),
        tool_calls(("get_chart", '{"chart_id": 1}')),
        final("Here is the chart."),
    )

    body = chat(profile, llm)

    found = json.loads(tool_message(llm, 1))
    assert (found["status"], found["candidates"][0]["id"]) == ("exact", 1)
    assert json.loads(tool_message(llm, 2)) == FOUND
    assert body["reply"] == "Here is the chart."


def test_chat_replies_when_the_database_is_unreachable(
    profile: ActiveProfile, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DB_PORT", "1")  # nothing listens there
    llm = ScriptedLLM(
        tool_calls(("get_chart", '{"chart_id": 1}')),
        final("The chart database is unavailable."),
    )

    body = chat(profile, llm)

    assert tool_message(llm, 1) == FAILED
    assert body["reply"] == "The chart database is unavailable."
