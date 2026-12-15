"""Embed RAG passages into rag_source and rag_chunk.

    python -m jazzbot.rag.ingest [--dry-run] RAG_DATA   (make ingest, make ingest-dry)

RAG_DATA holds one directory per source, its key: source.toml (name, license, citation,
sha256 and line count of chunks.jsonl, optional url, [embedding] settings) and
chunks.jsonl (one node per line: id, text, prev_id, next_id, metadata with source,
header, title, url). Any error refuses the whole source: never a partial index.
A source whose file, model and fingerprint (the vector of a fixed probe) are unchanged
is skipped without embedding; otherwise it is replaced in one transaction, so a
failure keeps the old index. Exit 1 only for a setup, embedding or database error.
"""

import argparse
import asyncio
import hashlib
import logging
import sys
import time
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Literal

import httpx2
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from sqlalchemy import delete, insert, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool

from jazzbot import traces
from jazzbot.config import Settings
from jazzbot.rag.embedder import Embedder, EmbeddingError, build_embedder
from jazzbot.rag.models import DIM, RagChunk, RagSource

# Embedded on every run to fingerprint the model. Changing it forces a re-ingest.
PROBE = "A fixed sentence that fingerprints the embedding model."
# Same model above this cosine: not 1.0, another device may differ in the last digits.
SAME_MODEL = 0.999
BATCH = 32  # texts per embedding request

# Not blank, and never stripped: the stored text stays as written.
NonBlank = Annotated[str, StringConstraints(pattern=r"\S")]


class EmbeddingInfo(BaseModel):
    model_config = ConfigDict(extra="allow")  # e.g. the engine: informative only

    model: NonBlank
    dim: Literal[1024]  # the vector column's size
    distance: Literal["cosine"]  # the distance the search uses
    doc_format: Annotated[str, StringConstraints(pattern=r"\{text\}")]
    query_format: Annotated[str, StringConstraints(pattern=r"\{query\}")]


class SourceInfo(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: NonBlank
    license: NonBlank
    citation: NonBlank
    url: str | None = None
    sha256: NonBlank
    chunks: int = Field(gt=0)
    embedding: EmbeddingInfo


class ChunkMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")  # stored whole

    source: str
    header: NonBlank
    title: NonBlank
    url: NonBlank


class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: NonBlank
    text: NonBlank
    prev_id: str | None = None
    next_id: str | None = None
    metadata: ChunkMetadata


@dataclass
class Source:
    name: str  # the directory: the key in rag_source
    info: SourceInfo
    chunks: list[Chunk]

    def documents(self) -> list[str]:
        """The texts to embed: doc_format applied (the header first, by default)."""
        fmt = self.info.embedding.doc_format
        return [fmt.format(header=c.metadata.header, text=c.text) for c in self.chunks]


@dataclass
class Summary:
    sources: int = 0
    sources_rejected: int = 0
    unchanged: int = 0
    replaced: int = 0
    chunks: int = 0  # valid chunks read
    dry_run: bool = False


def _errors(exc: ValidationError) -> str:
    # Locations and messages only: str(exc) would echo the values.
    return "; ".join(
        f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
    )


def read_source(directory: Path) -> Source:
    """The directory's source, fully validated, or ValueError with a short reason."""
    toml, path = directory / "source.toml", directory / "chunks.jsonl"
    for required in (toml, path):
        if not required.is_file():
            raise ValueError(f"no {required.name}")
    try:
        info = SourceInfo.model_validate(tomllib.loads(toml.read_text("utf-8")))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"invalid source.toml: {type(exc).__name__}") from None
    except ValidationError as exc:
        raise ValueError(f"invalid source.toml: {_errors(exc)}") from None
    # Fail here, not mid-run: a template with another placeholder raises on format().
    try:
        info.embedding.doc_format.format(header="", text="")
        info.embedding.query_format.format(query="")
    except KeyError, IndexError, ValueError:
        raise ValueError("invalid doc_format or query_format placeholders") from None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != info.sha256:
        raise ValueError("chunks.jsonl does not match the sha256 in source.toml")
    try:
        lines = raw.decode("utf-8").splitlines()  # strict: no replacement characters
    except UnicodeDecodeError:
        raise ValueError("chunks.jsonl is not UTF-8") from None
    if len(lines) != info.chunks:
        raise ValueError(f"chunks: {info.chunks} declared, {len(lines)} lines")
    chunks: list[Chunk] = []
    ids: set[str] = set()
    for number, line in enumerate(lines, start=1):
        try:
            chunk = Chunk.model_validate_json(line)
        except ValidationError as exc:
            raise ValueError(f"chunks.jsonl line {number}: {_errors(exc)}") from None
        if chunk.metadata.source != directory.name:
            raise ValueError(f"line {number}: metadata.source is not the directory")
        if chunk.id in ids:
            raise ValueError(f"line {number}: duplicate id")
        ids.add(chunk.id)
        chunks.append(chunk)
    return Source(directory.name, info, chunks)


async def _ingest(
    engine: AsyncEngine, embedder: Embedder, source: Source, summary: Summary
) -> None:
    """Skip the source if nothing changed, else replace it in one transaction."""
    started = time.monotonic()
    [probe] = await embedder.embed([PROBE])
    info = source.info
    async with engine.begin() as conn:
        unchanged = await conn.scalar(
            text(
                "SELECT sha256 = :sha256 AND model = :model AND doc_format = :fmt"
                " AND 1 - (fingerprint <=> CAST(:probe AS vector)) >= :same"
                " FROM rag_source WHERE name = :name"
            ),
            {
                "sha256": info.sha256,
                "model": embedder.model,
                "fmt": info.embedding.doc_format,
                "probe": probe,
                "same": SAME_MODEL,
                "name": source.name,
            },
        )
        if unchanged:
            summary.unchanged += 1
            traces.emit("ingest.unchanged", source=source.name)
            return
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
                model=embedder.model,
                doc_format=info.embedding.doc_format,
                query_format=info.embedding.query_format,
                fingerprint=probe,
            )
        )
        documents = source.documents()
        # Batch by batch: the vectors of the whole source never sit in memory.
        for start in range(0, len(documents), BATCH):
            vectors = await embedder.embed(documents[start : start + BATCH])
            chunks = source.chunks[start : start + BATCH]
            await conn.execute(
                insert(RagChunk),
                [
                    {
                        "id": c.id,
                        "source": source.name,
                        "text": c.text,
                        # The column name: a Core insert ignores the attribute (meta).
                        "metadata": c.metadata.model_dump()
                        | {"prev_id": c.prev_id, "next_id": c.next_id},
                        "embedding": v,
                    }
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )
    summary.replaced += 1
    seconds = round(time.monotonic() - started, 1)
    traces.emit(
        "ingest.replaced", source=source.name, chunks=len(documents), seconds=seconds
    )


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
            await _ingest(engine, embedder, source, summary)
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
