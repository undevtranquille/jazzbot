"""Read queries on jazz_sheet. Each takes a connection: the caller opens and returns it."""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from jazzbot.charts.search import Row, strip_accents

ROW_LIMIT = 20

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
    # Ends a slow query before the tool's own timeout; LOCAL: this transaction only.
    await conn.execute(text("SET LOCAL statement_timeout = '5s'"))
    # Stored titles carry no accents: an accented query would miss their trigrams.
    result = await conn.execute(
        _CANDIDATES, {"q": strip_accents(title), "limit": ROW_LIMIT}
    )
    return [Row(**row._mapping) for row in result]
