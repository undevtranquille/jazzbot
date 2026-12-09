"""find_tune against real pg_trgm: thresholds, close neighbours, and /v1/chat end to end.

Titles are invented dish names. Each test loads its own rows into a scratch database.
"""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from llm_doubles import ScriptedLLM, final, tool_calls
from sqlalchemy import Engine, create_engine, insert, text
from sqlalchemy.pool import NullPool

from jazzbot.agent.agent import Agent
from jazzbot.agent.tools.contract import call_tool
from jazzbot.agent.tools.find_tune import build_find_tune
from jazzbot.api.auth import create_token
from jazzbot.charts.models import JazzSheet
from jazzbot.config import Settings
from jazzbot.db import create_engine_from_settings
from jazzbot.llm.gateway import LLMGateway
from jazzbot.llm.profiles import ActiveProfile
from jazzbot.main import app

pytestmark = pytest.mark.integration

ALEMBIC_INI = Path(__file__).parents[1] / "alembic.ini"
SCRATCH_DB = "jazzbot_find_tune_test"
FAILED = "Error: tool 'find_tune' failed. Do not retry; tell the user."

# (title, composers, source); ids follow the insert order.
THRESHOLD_SET = [
    ("Sunday Cabbage Soup with Bacon", "Kkkk, L.", "Test Source"),
    ("Beef and Carrot Stew", "Kkkk, L.", "Test Source"),
    ("Leek & Potato Soup", "Kkkk, L.", "Test Source"),
    ("Onion Soup, The", "Kkkk, L.", "Test Source"),
    ("Flan", "Kkkk, L.", "Test Source"),
    ("Crepe", "Kkkk, L.", "Test Source"),
    ("Creme Brulee", "Kkkk, L.", "Test Source"),
]
NEIGHBOUR_SET = [
    ("Cabbage Soup", "Cccc, D.", "Test Source"),  # 1
    ("Cabbage Soup with Bacon", "Kkkk, L.", "Test Source"),  # 2
    ("Sunday Cabbage Soup", "Kkkk, L.", "Test Source"),  # 3
    ("Cabbage and Leek Soup", "Kkkk, L.", "Test Source"),  # 4
    # 5: same similarity as 6-8 but lower word_similarity, inserted before them.
    ("Cabbage Pot Soup", "Kkkk, L.", "Test Source"),
    ("Red Cabbage Soup", "Kkkk, L.", "Test Source"),  # 6
    ("Hot Cabbage Soup", "Kkkk, L.", "Test Source"),  # 7
    ("Cabbage Soup, The", "Hhhh, J.", "Test Source"),  # 8: same title as 1
    ("Stuffed Cabbage Rolls", "Kkkk, L.", "Test Source"),  # 9
    ("Braised Cabbage", "Kkkk, L.", "Test Source"),  # 10
    ("Cabbage Soup", "Cccc, D.", "Other Source"),  # 11: same tune as 1
]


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
        yield scratch
        scratch.dispose()
    with admin.connect() as conn:
        conn.execute(text(f"DROP DATABASE {SCRATCH_DB} WITH (FORCE)"))
    admin.dispose()


def load(engine: Engine, rows: list[tuple[str, str, str]]) -> None:
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE jazz_sheet RESTART IDENTITY"))
        for title, composers, source in rows:
            conn.execute(
                insert(JazzSheet).values(
                    title=title,
                    composers=composers,
                    source=source,
                    license="Invented",
                    tonality="C",
                    time_signature="4/4",
                    humdrum="**jazz\n*-",
                )
            )


def find(title: str, composer: str | None = None) -> dict[str, Any]:
    """The tool's JSON output, through the tool contract, as the agent calls it."""
    arguments = {"title": title} | ({"composer": composer} if composer else {})

    async def run() -> str:
        async_engine = create_engine_from_settings(Settings())
        try:
            tool_run = await call_tool(
                build_find_tune(async_engine), json.dumps(arguments)
            )
        finally:
            await async_engine.dispose()
        assert not tool_run.result.is_error, tool_run.result.content
        return tool_run.result.content

    output: dict[str, Any] = json.loads(asyncio.run(run()))
    return output


@pytest.mark.parametrize(
    ("query", "status"),
    [
        ("Sunday Cabbage Soup with Bacom", "ambiguous"),  # 1-letter typo
        ("Sunday Cabbage Soup wiht Bacon", "ambiguous"),  # 1 swap
        ("Sunday Cabagbe Soup wiht Bacon", "ambiguous"),  # 2 swaps
        ("Snuday Cabagbe Suop wiht Bacon", "ambiguous"),  # 4 swaps: sim 0.364
        ("Snuday Cabagbe Suop wiht Bacno", "not_found"),  # 5 swaps: sim 0.277
        ("Cabbage Bacon", "ambiguous"),  # partial, two words
        ("Cabbage Bacom", "ambiguous"),  # partial, two words, one typo
        ("Cabagbe Bacno", "not_found"),  # partial, two words, two swaps
        ("Cabbage", "ambiguous"),  # partial, one word: word_similarity 1.0
        ("Cabage", "ambiguous"),  # one word, dropped letter: word_similarity 0.667
        ("Cabagbe", "not_found"),  # one word, swap: below both thresholds
        ("Flon", "not_found"),  # 4 letters, wrong letter: sim 0.250
        ("Crope", "ambiguous"),  # 5 letters, wrong letter: sim 0.333
        ("Beef and Carot Stew", "ambiguous"),  # dropped letter
        ("Beef and Carrut Stew", "ambiguous"),  # wrong letter
        ("The Onion Soup", "exact"),  # article at the other end
        ("Leek and Potato Soup", "exact"),  # & written as "and"
        ("Crème brûlée", "exact"),  # accented query, unaccented title
        ("Grilled Sardines", "not_found"),  # unrelated
    ],
)
def test_query_status(engine: Engine, query: str, status: str) -> None:
    load(engine, THRESHOLD_SET)

    assert find(query)["status"] == status


@pytest.mark.parametrize(
    ("query", "composer", "status", "ids", "more"),
    [
        # 6-8 tie and come in id order; 5 comes after them (lower word_similarity).
        ("Cabage Soup", None, "ambiguous", [1, 6, 7, 8, 5], True),
        ("Red Cabbage Soup", None, "exact", [6], False),
        # Two exacts (1 and 11 are one tune): only those two, no neighbours.
        ("Cabbage Soup", None, "ambiguous", [1, 8], False),
        ("Cabbage Soup", "D. Cccc", "exact", [1], False),
        ("Cabbage", None, "ambiguous", [1, 10, 5, 6, 7], True),
    ],
)
def test_neighbours(
    engine: Engine,
    query: str,
    composer: str | None,
    status: str,
    ids: list[int],
    more: bool,
) -> None:
    load(engine, NEIGHBOUR_SET)

    output = find(query, composer)

    assert output["status"] == status
    assert [c["id"] for c in output["candidates"]] == ids
    assert output["more"] is more


def chat(profile: ActiveProfile, llm: ScriptedLLM) -> dict[str, Any]:
    """POST /v1/chat through the real lifespan, with find_tune over a scripted LLM."""
    with TestClient(app) as client:
        app.state.agent = Agent(
            LLMGateway(profile, mock_handler=llm),
            [build_find_tune(app.state.engine)],
        )
        response = client.post(
            "/v1/chat",
            json={"message": "Show me a tune"},
            headers={"Authorization": f"Bearer {create_token()}"},
        )
    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    return body


def tool_message(llm: ScriptedLLM) -> str:
    content: str = llm.requests[1]["messages"][-1]["content"]
    return content


@pytest.mark.parametrize(
    ("query", "status"),
    [
        ("The Onion Soup", "exact"),
        ("Cabbage", "ambiguous"),
        ("Grilled Sardines", "not_found"),
    ],
)
def test_chat_follows_each_status(
    engine: Engine, profile: ActiveProfile, query: str, status: str
) -> None:
    load(engine, THRESHOLD_SET)
    llm = ScriptedLLM(
        tool_calls(("find_tune", json.dumps({"title": query}))), final("Here it is.")
    )

    body = chat(profile, llm)

    assert json.loads(tool_message(llm))["status"] == status
    assert body["reply"] == "Here it is."


def test_chat_replies_when_the_database_is_unreachable(
    profile: ActiveProfile, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DB_PORT", "1")  # nothing listens there
    llm = ScriptedLLM(
        tool_calls(("find_tune", '{"title": "Cabbage"}')),
        final("The chart database is unavailable."),
    )

    body = chat(profile, llm)

    assert tool_message(llm) == FAILED
    assert body["reply"] == "The chart database is unavailable."
