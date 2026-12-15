"""Embed RAG passages into rag_source and rag_chunk.

    python -m jazzbot.rag.ingest [--dry-run] RAG_DATA   (make ingest, make ingest-dry)

For each source directory of RAG_DATA (format in schema.py): read and validate it
(sources.py), refusing it whole on any error. A source whose file, model and fingerprint
(the vector of a fixed probe) are unchanged is skipped without embedding; otherwise it
is replaced in one transaction (store.py), so a failure keeps the old index.
Exit 1 only for a setup, embedding or database error.
"""

import argparse
import asyncio
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx2
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool

from jazzbot import traces
from jazzbot.config import Settings
from jazzbot.rag import store
from jazzbot.rag.embedder import Embedder, EmbeddingError, build_embedder
from jazzbot.rag.models import DIM
from jazzbot.rag.sources import Source, read_source

# Embedded on every run to fingerprint the model. Changing it forces a re-ingest.
PROBE = "A fixed sentence that fingerprints the embedding model."
# Same model above this cosine: not 1.0, another device may differ in the last digits.
SAME_MODEL_COSINE = 0.999
BATCH_SIZE = 32  # texts per embedding request


@dataclass
class Summary:
    sources: int = 0
    sources_rejected: int = 0
    unchanged: int = 0
    replaced: int = 0
    chunks: int = 0  # valid chunks read
    dry_run: bool = False


async def _ingest(engine: AsyncEngine, embedder: Embedder, source: Source) -> bool:
    """Skip the source if nothing changed, else replace it in one transaction.
    True if it was replaced."""
    started = time.monotonic()
    [probe] = await embedder.embed([PROBE])
    async with engine.begin() as conn:
        if await store.is_unchanged(
            conn, source, embedder.model, probe, SAME_MODEL_COSINE
        ):
            traces.emit("ingest.unchanged", source=source.name)
            return False
        await store.replace_source(conn, source, embedder.model, probe)
        documents = source.documents()
        # Batch by batch: the vectors of the whole source never sit in memory.
        for start in range(0, len(documents), BATCH_SIZE):
            end = start + BATCH_SIZE
            vectors = await embedder.embed(documents[start:end])
            await store.insert_chunks(
                conn, source.name, source.chunks[start:end], vectors
            )
    seconds = round(time.monotonic() - started, 1)
    traces.emit(
        "ingest.replaced", source=source.name, chunks=len(documents), seconds=seconds
    )
    return True


async def run(
    data: Path, engine: AsyncEngine | None, embedder: Embedder | None
) -> Summary:
    """Read RAG_DATA, then embed and write it; without engine or embedder, the dry run
    (no connection, no request)."""
    summary = Summary(dry_run=engine is None or embedder is None)
    for entry in sorted(data.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(".") or not entry.is_dir():
            continue
        try:
            source = read_source(entry)
            # Evaluated with one model: never indexed with another.
            if embedder and source.info.embedding.model != embedder.model:
                raise ValueError("embedding.model is not EMBED_MODEL")
        except ValueError as exc:
            summary.sources_rejected += 1
            traces.emit(
                "ingest.source_rejected",
                logging.WARNING,
                directory=entry.name,
                reason=str(exc),
            )
            continue
        summary.sources += 1
        summary.chunks += len(source.chunks)
        if engine and embedder:
            if await _ingest(engine, embedder, source):
                summary.replaced += 1
            else:
                summary.unchanged += 1
    traces.emit("ingest.summary", **asdict(summary))
    return summary


async def _run_with_settings(data: Path, settings: Settings) -> None:
    engine = create_async_engine(
        settings.database_url, poolclass=NullPool, connect_args={"connect_timeout": 5}
    )
    embedder = build_embedder(settings, DIM)
    try:
        await run(data, engine, embedder)
    finally:
        await embedder.aclose()
        await engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m jazzbot.rag.ingest")
    parser.add_argument("data", type=Path, help="one folder per source")
    parser.add_argument(
        "--dry-run", action="store_true", help="validate only: no database, no network"
    )
    args = parser.parse_args(argv)
    if not args.data.is_dir():
        traces.emit("ingest.failed", logging.ERROR, error_type="NotADirectoryError")
        return 1
    try:
        if args.dry_run:
            asyncio.run(run(args.data, None, None))
        else:
            asyncio.run(_run_with_settings(args.data, Settings()))
    except (
        ValidationError,  # settings
        OSError,
        SQLAlchemyError,
        httpx2.HTTPError,
        EmbeddingError,
    ) as exc:
        # The type only: a message may carry connection details or passage text.
        traces.emit("ingest.failed", logging.ERROR, error_type=type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    traces.configure()
    sys.exit(main())
