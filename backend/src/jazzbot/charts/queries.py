"""Read queries on jazz_sheet. Each takes a connection: the caller opens and returns it."""

from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from jazzbot.charts.search import Row, strip_accents

ROW_LIMIT = 20
# Ends a slow query before the tool's own timeout; LOCAL: this transaction only.
_STATEMENT_TIMEOUT = text("SET LOCAL statement_timeout = '5s'")

# Found by either operator, at pg_trgm's default thresholds: % (similarity >= 0.3)
# matches a whole title, <% (word_similarity >= 0.6) a part of one. Ranked by the
# closeness of the whole title first.
_CANDIDATES = text(
    """
    SELECT id, title, composers, year,
           similarity(title, :q) AS similarity,
           word_similarity(:q, title) AS word_similarity
    FROM jazz_sheet
    WHERE title % :q OR :q <% title
    ORDER BY similarity DESC, word_similarity DESC, id
    LIMIT :limit
    """
)


async def find_candidates(conn: AsyncConnection, title: str) -> list[Row]:
    await conn.execute(_STATEMENT_TIMEOUT)
    # Stored titles carry no accents: an accented query would miss their trigrams.
    result = await conn.execute(
        _CANDIDATES, {"q": strip_accents(title), "limit": ROW_LIMIT}
    )
    return [Row(**row._mapping) for row in result]


_SHEET = text(
    """
    SELECT id, title, composers, year, tonality, time_signature, source, license,
           humdrum
    FROM jazz_sheet
    WHERE id = :id
    """
)


@dataclass(frozen=True)
class Sheet:
    id: int
    title: str
    composers: str
    year: int | None
    tonality: str
    time_signature: str
    source: str
    license: str
    humdrum: str


async def get_sheet(conn: AsyncConnection, sheet_id: int) -> Sheet | None:
    await conn.execute(_STATEMENT_TIMEOUT)
    row = (await conn.execute(_SHEET, {"id": sheet_id})).one_or_none()
    return Sheet(**row._mapping) if row is not None else None
