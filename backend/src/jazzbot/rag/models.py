"""The RAG tables, mirrored by migration 0002 (`alembic check` catches a drift).

No CHECK constraints: ingestion, the only writer, validates every field first.
"""

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Text, cast, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql.base import ischema_names
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql.elements import BindParameter, ColumnElement
from sqlalchemy.types import UserDefinedType

from jazzbot.db import Base

# The embedding size, fixed by the column type: another model size needs a migration.
DIM = 1024


class Vector(UserDefinedType[list[float]]):
    """pgvector's `vector(n)` without the pgvector package: a list[float] goes out as
    double precision[] and is cast in SQL, which also checks the dimension."""

    cache_ok = True

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def get_col_spec(self, **kw: Any) -> str:
        return f"VECTOR({self.dim})"

    def bind_expression(
        self, bindvalue: BindParameter[list[float]]
    ) -> ColumnElement[list[float]]:
        return cast(bindvalue, self)


# Reflection (alembic check) reads `vector(1024)` as Vector(1024), not an unknown type.
ischema_names["vector"] = Vector


class RagSource(Base):
    """One ingested source: its attribution, and what its vectors were made with."""

    __tablename__ = "rag_source"

    name: Mapped[str] = mapped_column(Text, primary_key=True)  # the directory name
    title: Mapped[str] = mapped_column(Text)
    license: Mapped[str] = mapped_column(Text)
    citation: Mapped[str] = mapped_column(Text)
    url: Mapped[str | None] = mapped_column(Text)
    sha256: Mapped[str] = mapped_column(Text)  # of chunks.jsonl
    model: Mapped[str] = mapped_column(Text)
    doc_format: Mapped[str] = mapped_column(Text)
    query_format: Mapped[str] = mapped_column(Text)  # how search must embed a question
    # A fixed probe sentence's vector: a fresh probe far from it means another model.
    fingerprint: Mapped[list[float]] = mapped_column(Vector(DIM))
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class RagChunk(Base):
    """One passage: its text (without the header), its metadata and its vector."""

    __tablename__ = "rag_chunk"

    id: Mapped[str] = mapped_column(Text, primary_key=True)  # the node id
    source: Mapped[str] = mapped_column(
        Text, ForeignKey("rag_source.name", ondelete="CASCADE"), index=True
    )
    text: Mapped[str] = mapped_column(Text)
    # `metadata` is taken by the declarative base: only the attribute is renamed.
    meta: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB)
    embedding: Mapped[list[float]] = mapped_column(Vector(DIM))
