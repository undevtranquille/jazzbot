"""Read queries for search_docs. Each takes a connection: the caller opens and returns it."""

from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

# Ends a slow query before the tool's own timeout; LOCAL: this transaction only.
_STATEMENT_TIMEOUT = text("SET LOCAL statement_timeout = '5s'")

_INDEX_CONFIG = text(
    "SELECT DISTINCT model, query_format FROM rag_source ORDER BY 1, 2"
)


async def index_config(conn: AsyncConnection) -> list[tuple[str, str]]:
    """Each (model, query_format) the stored vectors were made with; [] if none."""
    await conn.execute(_STATEMENT_TIMEOUT)
    return [(r.model, r.query_format) for r in await conn.execute(_INDEX_CONFIG)]


# The id breaks ties: two identical calls return the same order.
_NEAREST = text(
    """
    SELECT c.id, c.text,
           c.metadata->>'title' AS title, c.metadata->>'header' AS section,
           c.metadata->>'url' AS url,
           s.title AS source_title, s.license, s.citation,
           1 - (c.embedding <=> CAST(:q AS vector)) AS score
    FROM rag_chunk c JOIN rag_source s ON s.name = c.source
    ORDER BY score DESC, c.id
    LIMIT :k
    """
)


@dataclass(frozen=True)
class Passage:
    id: str
    text: str
    title: str
    section: str
    url: str
    source_title: str
    license: str
    citation: str
    score: float  # cosine similarity


async def nearest(conn: AsyncConnection, vector: list[float], k: int) -> list[Passage]:
    """The k passages closest to `vector`, closest first."""
    await conn.execute(_STATEMENT_TIMEOUT)
    result = await conn.execute(_NEAREST, {"q": vector, "k": k})
    return [Passage(**row._mapping) for row in result]
