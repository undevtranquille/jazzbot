"""search_docs through /v1/chat, against a real PostgreSQL with pgvector.

Invented passages, loaded by the real ingestion; a fake embedding server and a scripted
LLM: no network.
"""

import asyncio
import io
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx2
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from llm_doubles import ScriptedLLM, final, lines, tool_calls
from rag_doubles import (
    HEADER,
    MODEL,
    TEXTS,
    URL,
    FakeEmbeddings,
    embedder,
    node,
    write_source,
)
from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from jazzbot.agent.agent import Agent
from jazzbot.agent.tools.search_docs import build_search_docs
from jazzbot.api.auth import create_token
from jazzbot.config import Settings
from jazzbot.llm.gateway import LLMGateway
from jazzbot.llm.profiles import ActiveProfile
from jazzbot.main import app
from jazzbot.rag.ingest import run

pytestmark = pytest.mark.integration

SCRATCH_DB = "jazzbot_search_docs_test"
FAILED = "Error: tool 'search_docs' failed. Do not retry; tell the user."
QUERY = "quovian scale"
FILLERS = [f"Filler passage {n} on an invented glorp." for n in range(9)]


@pytest.fixture(scope="module", autouse=True)
def scratch_db() -> Iterator[None]:
    """A migrated scratch database; DB_NAME points the app's lifespan at it."""
    admin = create_engine(
        Settings().database_url, isolation_level="AUTOCOMMIT", poolclass=NullPool
    )
    with admin.connect() as conn:
        conn.execute(text(f"DROP DATABASE IF EXISTS {SCRATCH_DB} WITH (FORCE)"))
        conn.execute(text(f"CREATE DATABASE {SCRATCH_DB}"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DB_NAME", SCRATCH_DB)
        command.upgrade(Config(str(Path(__file__).parents[1] / "alembic.ini")), "head")
        yield
    with admin.connect() as conn:
        conn.execute(text(f"DROP DATABASE {SCRATCH_DB} WITH (FORCE)"))
    admin.dispose()


def load(data: Path, texts: list[str]) -> None:
    """Empty the index, then ingest `texts` (if any) as one invented source."""

    async def go() -> None:
        engine = create_async_engine(Settings().database_url, poolclass=NullPool)
        try:
            async with engine.begin() as conn:
                await conn.execute(text("TRUNCATE rag_source CASCADE"))
            if texts:
                nodes = [node("alpha", i, t) for i, t in enumerate(texts)]
                # A prefix, so the test sees the query go through query_format.
                write_source(
                    data, nodes=nodes, embedding={"query_format": "query: {query}"}
                )
                await run(data, engine, embedder(FakeEmbeddings()))
        finally:
            await engine.dispose()

    asyncio.run(go())


def chat(profile: ActiveProfile, handler: Any, model: str = MODEL) -> str:
    """One /v1/chat turn whose scripted LLM calls search_docs once: what the tool
    sent the model."""
    llm = ScriptedLLM(
        tool_calls(("search_docs", json.dumps({"query": QUERY}))), final("Sourced.")
    )
    with TestClient(app) as client:
        search_docs = build_search_docs(
            app.state.engine, embedder(handler, model), log_content=profile.log_content
        )
        app.state.agent = Agent(LLMGateway(profile, mock_handler=llm), [search_docs])
        response = client.post(
            "/v1/chat",
            json={"message": "Tell me about an invented scale"},
            headers={"Authorization": f"Bearer {create_token()}"},
        )
    # A tool failure never fails the request: the model gets it and still answers.
    assert response.status_code == 200
    assert response.json()["reply"] == "Sourced."
    content: str = llm.requests[1]["messages"][-1]["content"]
    return content


@pytest.mark.parametrize(("stored", "returned"), [(3, 3), (12, 10)])
def test_found_passages_reach_the_model_with_their_citation(
    tmp_path: Path, profile: ActiveProfile, stored: int, returned: int
) -> None:
    load(tmp_path, [*TEXTS, *FILLERS][:stored])
    fake = FakeEmbeddings()

    result = json.loads(chat(profile, fake))

    # Only the agent's query is embedded, once, as query_format writes it.
    assert fake.requests == [{"model": MODEL, "input": [f"query: {QUERY}"]}]
    assert result["status"] == "found"
    assert len(result["passages"]) == returned
    assert result["passages"][0] == {
        "title": "Invented Topic",
        "section": HEADER,
        "url": URL,
        "text": TEXTS[2],
    }
    assert result["sources"] == [
        {
            "title": "Invented Test Set",
            "license": "CC0-1.0",
            "citation": "Invented for the tests",
        }
    ]


@pytest.mark.parametrize(
    ("texts", "model", "expected"),
    [
        ([], MODEL, '{"status":"empty"}'),
        # Vectors made by another model: comparing them would rank at random.
        (list(TEXTS), "another-model", FAILED),
    ],
    ids=["empty_index", "other_model"],
)
def test_no_embedding_request_without_a_usable_index(
    tmp_path: Path, profile: ActiveProfile, texts: list[str], model: str, expected: str
) -> None:
    load(tmp_path, texts)
    fake = FakeEmbeddings()

    assert chat(profile, fake, model) == expected
    assert fake.requests == []


def unreachable(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("simulated", request=request)


@pytest.mark.parametrize(
    ("handler", "db_port"),
    # Factories: a fresh fake per run, so a rerun never sees an old request count.
    [
        (lambda: FakeEmbeddings(fail_on=1), None),
        (lambda: unreachable, None),
        (FakeEmbeddings, "1"),
    ],
    ids=["embedding_500", "embedding_unreachable", "database_unreachable"],
)
def test_failure_is_told_to_the_model_and_the_chat_goes_on(
    tmp_path: Path,
    profile: ActiveProfile,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    handler: Callable[[], Any],
    db_port: str | None,
) -> None:
    load(tmp_path, list(TEXTS))
    if db_port:
        monkeypatch.setenv("DB_PORT", db_port)  # nothing listens there
    private = profile.model_copy(update={"log_content": False})  # as in prod

    assert chat(private, handler()) == FAILED
    # The lifespan sends trace lines to stdout.
    out = capsys.readouterr().out
    [event] = [e for e in lines(io.StringIO(out)) if e["event"] == "rag.search"]
    assert event["error_type"]
    assert QUERY not in out
