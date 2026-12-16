"""search_docs without a database: what reaches the model and what reaches the traces."""

import io
import json
from typing import Any, cast

import pytest
from llm_doubles import ScriptedLLM, final, lines, tool_calls
from rag_doubles import HEADER, MODEL, URL, FakeEmbeddings, embedder
from sqlalchemy.ext.asyncio import AsyncEngine
from test_agent import StubEngine
from test_telemetry import Tracing, dump, tracing, turn  # noqa: F401 - fixture

from jazzbot.agent.tools import search_docs as module
from jazzbot.llm.profiles import ActiveProfile
from jazzbot.rag.search import Passage

# Invented: the agent's query and passage texts, each easy to find in a trace.
QUERY = "zorblat brass loops"
SHORT = "The zorblat is an invented instrument."
LONG = "glorp " * 1000  # 6000 characters: above MAX_PASSAGE_CHARS


def passage(n: int, text: str) -> Passage:
    return Passage(
        id=f"alpha:1-{n}",
        text=text,
        title="Invented Topic",
        section=HEADER,
        url=URL,
        source_title="Invented Test Set",
        license="CC0-1.0",
        citation="Invented for the tests",
        score=0.9 - n / 10,
    )


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    # The queries are stubbed: the database is covered by test_search_docs_db.py.
    async def index_config(conn: object) -> list[tuple[str, str]]:
        return [(MODEL, "{query}")]

    async def nearest(conn: object, vector: list[float], k: int) -> list[Passage]:
        return [passage(0, SHORT), passage(1, LONG)]

    monkeypatch.setattr(module, "index_config", index_config)
    monkeypatch.setattr(module, "nearest", nearest)


@pytest.mark.parametrize("log_content", [False, True])
def test_passages_are_bounded_and_traced_with_text_only_with_log_content(
    stubbed: None,
    profile: ActiveProfile,
    stream: io.StringIO,
    tracing: Tracing,  # noqa: F811 - the fixture imported above
    log_content: bool,
) -> None:
    exporter = tracing(log_content)
    llm = ScriptedLLM(
        tool_calls(("search_docs", json.dumps({"query": QUERY}))), final("Sourced.")
    )
    tool = module.build_search_docs(
        cast(AsyncEngine, StubEngine()),
        embedder(FakeEmbeddings()),
        log_content=log_content,
    )

    turn(profile.model_copy(update={"log_content": log_content}), llm, tools=[tool])

    result: dict[str, Any] = json.loads(llm.requests[1]["messages"][-1]["content"])
    # A long passage is cut: it bounds what reaches the LLM.
    assert [len(p["text"]) for p in result["passages"]] == [
        len(SHORT),
        module.MAX_PASSAGE_CHARS,
    ]
    [event] = [e for e in lines(stream) if e["event"] == "rag.search"]
    assert (event["model"], event["top_k"]) == (MODEL, module.TOP_K)
    assert (event["chunk_ids"], event["scores"]) == (
        ["alpha:1-0", "alpha:1-1"],
        [0.9, 0.8],
    )
    spans = exporter.get_finished_spans()
    assert {"rag.search", "rag.embed"} <= {s.name for s in spans}
    exported = stream.getvalue() + dump(spans)
    for text in (QUERY, SHORT):
        assert (text in exported) is log_content
