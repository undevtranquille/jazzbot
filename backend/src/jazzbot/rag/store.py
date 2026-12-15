"""Writes to rag_source and rag_chunk. Each takes a connection: the caller owns the
transaction, so a source is replaced whole or not at all.

Vectors come in as lists: this module never calls the embedding server.
"""

from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, insert, text
from sqlalchemy.ext.asyncio import AsyncConnection

from jazzbot.rag.models import RagChunk, RagSource
from jazzbot.rag.schema import Chunk
from jazzbot.rag.sources import Source

# Same file, same model and template, and a probe vector close to the stored one.
# No row (a new source) gives NULL.
_UNCHANGED = text(
    """
    SELECT sha256 = :sha256 AND model = :model AND doc_format = :doc_format
           AND 1 - (fingerprint <=> CAST(:probe AS vector)) >= :min_cosine
    FROM rag_source WHERE name = :name
    """
)


async def is_unchanged(
    conn: AsyncConnection,
    source: Source,
    model: str,
    probe: list[float],
    min_cosine: float,
) -> bool:
    """True if the stored source was made from this file with this model."""
    unchanged = await conn.scalar(
        _UNCHANGED,
        {
            "sha256": source.info.sha256,
            "model": model,
            "doc_format": source.info.embedding.doc_format,
            "probe": probe,
            "min_cosine": min_cosine,
            "name": source.name,
        },
    )
    return bool(unchanged)


async def replace_source(
    conn: AsyncConnection, source: Source, model: str, probe: list[float]
) -> None:
    """Delete the stored source and its chunks, then insert its new rag_source row."""
    info = source.info
    # The cascade deletes the old chunks. Readers keep the old index until commit.
    await conn.execute(delete(RagSource).where(RagSource.name == source.name))
    await conn.execute(
        insert(RagSource).values(
            name=source.name,
            title=info.name,
            license=info.license,
            citation=info.citation,
            url=info.url,
            sha256=info.sha256,
            model=model,
            doc_format=info.embedding.doc_format,
            query_format=info.embedding.query_format,
            fingerprint=probe,
        )
    )


async def insert_chunks(
    conn: AsyncConnection,
    source_name: str,
    chunks: Sequence[Chunk],
    vectors: Sequence[list[float]],
) -> None:
    """One rag_chunk row per chunk, with its vector (same order, same length)."""
    rows = [_chunk_row(source_name, c, v) for c, v in zip(chunks, vectors, strict=True)]
    await conn.execute(insert(RagChunk), rows)


def _chunk_row(source_name: str, chunk: Chunk, vector: list[float]) -> dict[str, Any]:
    return {
        "id": chunk.id,
        "source": source_name,
        "text": chunk.text,
        # The column name: a Core insert ignores the attribute (meta).
        "metadata": chunk.metadata.model_dump()
        | {"prev_id": chunk.prev_id, "next_id": chunk.next_id},
        "embedding": vector,
    }
