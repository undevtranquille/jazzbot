"""RAG ingestion against a real PostgreSQL, with a fake embedding server.

Runs on a scratch database created and migrated here, dropped afterwards: the dev
database is never touched. No test reaches a real embedding server: CI has none.
"""

import asyncio
import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from llm_doubles import lines
from rag_doubles import (
    HEADER,
    MODEL,
    TEXTS,
    URL,
    FakeEmbeddings,
    embedder,
    node,
    vector,
    write_source,
)
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool

from jazzbot.config import Settings
from jazzbot.rag.ingest import Summary, main, run
from jazzbot.rag.search import Passage, index_config, nearest

pytestmark = pytest.mark.integration

SCRATCH_DB = "jazzbot_rag_test"
NEW_TEXT = "A brand new invented passage."


@pytest.fixture(scope="module")
def engines() -> Iterator[tuple[Engine, AsyncEngine]]:
    """A sync engine to read rows, an async one for the ingestion (as in main)."""
    admin = create_engine(
        Settings().database_url, isolation_level="AUTOCOMMIT", poolclass=NullPool
    )
    with admin.connect() as conn:
        conn.execute(text(f"DROP DATABASE IF EXISTS {SCRATCH_DB} WITH (FORCE)"))
        conn.execute(text(f"CREATE DATABASE {SCRATCH_DB}"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DB_NAME", SCRATCH_DB)
        command.upgrade(Config(str(Path(__file__).parents[1] / "alembic.ini")), "head")
        url = Settings().database_url
        sync = create_engine(url, poolclass=NullPool)
        # NullPool: each asyncio.run has its own loop; no connection crosses them.
        yield sync, create_async_engine(url, poolclass=NullPool)
        sync.dispose()
    with admin.connect() as conn:
        conn.execute(text(f"DROP DATABASE {SCRATCH_DB} WITH (FORCE)"))
    admin.dispose()


@pytest.fixture
def db(engines: tuple[Engine, AsyncEngine]) -> Engine:
    # The ingestion commits its own transaction: each test starts empty.
    with engines[0].begin() as conn:
        conn.execute(text("TRUNCATE rag_source CASCADE"))
    return engines[0]


def ingest(
    engines: tuple[Engine, AsyncEngine], data: Path, fake: FakeEmbeddings
) -> Summary:
    return asyncio.run(run(data, engines[1], embedder(fake)))


def rows(db: Engine, sql: str) -> list[Any]:
    with db.connect() as conn:
        return list(conn.execute(text(sql)).all())


def events(stream: io.StringIO, name: str) -> list[dict[str, Any]]:
    return [line for line in lines(stream) if line["event"] == name]


def test_first_ingest(
    tmp_path: Path, engines: tuple[Engine, AsyncEngine], db: Engine
) -> None:
    write_source(tmp_path)
    fake = FakeEmbeddings()

    summary = ingest(engines, tmp_path, fake)

    assert (summary.replaced, summary.unchanged, summary.chunks) == (1, 0, 3)
    assert rows(db, "SELECT name, title, model FROM rag_source") == [
        ("alpha", "Invented Test Set", "test-embed")
    ]
    assert rows(db, "SELECT id, text FROM rag_chunk ORDER BY id") == [
        (f"alpha:1-{i}", t) for i, t in enumerate(TEXTS)
    ]
    # The node metadata is kept whole, with the neighbours' ids.
    [(metadata,)] = rows(db, "SELECT metadata FROM rag_chunk WHERE id = 'alpha:1-1'")
    assert (metadata["header"], metadata["prev_id"]) == (HEADER, "alpha:1-0")
    # Documents are embedded with their header first (doc_format).
    assert f"{HEADER}\n{TEXTS[0]}" in fake.requests[1]["input"]


def test_rerun_embeds_only_the_probe(
    tmp_path: Path,
    engines: tuple[Engine, AsyncEngine],
    db: Engine,
    stream: io.StringIO,
) -> None:
    write_source(tmp_path)
    ingest(engines, tmp_path, FakeEmbeddings())
    fake = FakeEmbeddings()

    summary = ingest(engines, tmp_path, fake)

    assert (summary.replaced, summary.unchanged) == (0, 1)
    assert len(fake.requests) == 1
    assert events(stream, "ingest.unchanged")


def test_changed_file_replaces_source(
    tmp_path: Path, engines: tuple[Engine, AsyncEngine], db: Engine
) -> None:
    write_source(tmp_path)
    ingest(engines, tmp_path, FakeEmbeddings())
    write_source(tmp_path, nodes=[node("alpha", 0, NEW_TEXT)])

    assert ingest(engines, tmp_path, FakeEmbeddings()).replaced == 1
    # Old chunks are gone, not left next to the new ones.
    assert rows(db, "SELECT id, text FROM rag_chunk") == [("alpha:1-0", NEW_TEXT)]


def test_other_model_replaces_source(
    tmp_path: Path, engines: tuple[Engine, AsyncEngine], db: Engine
) -> None:
    # Same name, same file, other vectors: the fingerprint tells them apart.
    write_source(tmp_path)
    ingest(engines, tmp_path, FakeEmbeddings())

    assert ingest(engines, tmp_path, FakeEmbeddings(salt="retrained")).replaced == 1


def test_failure_keeps_previous_index(
    tmp_path: Path, engines: tuple[Engine, AsyncEngine], db: Engine
) -> None:
    write_source(tmp_path)
    ingest(engines, tmp_path, FakeEmbeddings())
    before = rows(db, "SELECT id, text FROM rag_chunk ORDER BY id")
    write_source(tmp_path, nodes=[node("alpha", 0, NEW_TEXT)])

    # Request 1 is the probe; request 2, the first batch, fails mid-replacement.
    with pytest.raises(Exception):  # noqa: B017 - any failure must roll back
        ingest(engines, tmp_path, FakeEmbeddings(fail_on=2))

    assert rows(db, "SELECT id, text FROM rag_chunk ORDER BY id") == before


def test_source_for_another_model_refused(
    tmp_path: Path,
    engines: tuple[Engine, AsyncEngine],
    db: Engine,
    stream: io.StringIO,
) -> None:
    # The passages were evaluated with one model: never indexed with another.
    write_source(tmp_path, embedding={"model": "some-other-model"})
    fake = FakeEmbeddings()

    assert ingest(engines, tmp_path, fake).sources_rejected == 1
    assert fake.requests == []
    assert rows(db, "SELECT id FROM rag_chunk") == []
    assert "model" in events(stream, "ingest.source_rejected")[0]["reason"]


def test_search_finds_the_matching_passage_with_its_citation(
    tmp_path: Path, engines: tuple[Engine, AsyncEngine], db: Engine
) -> None:
    write_source(tmp_path)
    ingest(engines, tmp_path, FakeEmbeddings())

    async def search() -> tuple[list[tuple[str, str]], list[Passage]]:
        async with engines[1].connect() as conn:
            config = await index_config(conn)
            return config, await nearest(conn, vector("quovian scale"), 2)

    config, passages = asyncio.run(search())

    # What search_docs must embed the question with.
    assert config == [(MODEL, "{query}")]
    assert len(passages) == 2
    assert passages[0].score > passages[1].score  # a similarity, not a distance
    first = passages[0]
    assert (first.id, first.text) == ("alpha:1-2", TEXTS[2])
    assert (first.title, first.section, first.url) == (
        "Invented Topic",
        HEADER,
        URL,
    )
    assert (first.source_title, first.license, first.citation) == (
        "Invented Test Set",
        "CC0-1.0",
        "Invented for the tests",
    )


def test_unreachable_embedding_server_exits_1(
    tmp_path: Path, db: Engine, stream: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_source(tmp_path)
    monkeypatch.setenv("DB_NAME", SCRATCH_DB)
    # A closed local port: refused at once. Never a real server.
    monkeypatch.setenv("EMBED_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("EMBED_MODEL", "test-embed")

    assert main([str(tmp_path)]) == 1
    assert events(stream, "ingest.failed")[0]["error_type"] == "ConnectError"
    assert rows(db, "SELECT id FROM rag_chunk") == []
