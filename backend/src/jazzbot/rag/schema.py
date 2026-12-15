"""The input contract of a RAG source: what source.toml and chunks.jsonl must hold.

RAG_DATA holds one directory per source, its key:
- source.toml: name, license, citation, the sha256 and line count of chunks.jsonl, an
  optional url, and an [embedding] table (model, dim, distance, doc_format, query_format).
- chunks.jsonl: one passage per line: id, text, prev_id, next_id, and metadata with
  source (the directory), header, title and url.

Validation only: reading the files is in sources.py.
"""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)

from jazzbot.rag.models import DIM

# Not blank, and never stripped: the stored text stays as written.
NonBlank = Annotated[str, StringConstraints(pattern=r"\S")]


def _check_template(template: str, required: str, *names: str) -> str:
    """`template` must use {required} and no placeholder other than `names`: checked here,
    since format() would otherwise raise mid-run."""
    if f"{{{required}}}" not in template:
        raise ValueError(f"must contain {{{required}}}")
    try:
        template.format(**dict.fromkeys(names, ""))
    except KeyError, IndexError, ValueError:
        raise ValueError(f"placeholders other than {names}") from None
    return template


class EmbeddingInfo(BaseModel):
    model_config = ConfigDict(extra="allow")  # e.g. the engine: informative only

    model: NonBlank
    dim: int  # the vector column's size
    distance: Literal["cosine"]  # the distance the search uses
    doc_format: str  # how a passage is embedded: {header} and {text}
    query_format: str  # how search must embed a question: {query}

    @field_validator("dim")
    @classmethod
    def _column_size(cls, value: int) -> int:
        if value != DIM:
            raise ValueError(f"must be {DIM}")
        return value

    @field_validator("doc_format")
    @classmethod
    def _doc_template(cls, value: str) -> str:
        return _check_template(value, "text", "header", "text")

    @field_validator("query_format")
    @classmethod
    def _query_template(cls, value: str) -> str:
        return _check_template(value, "query", "query")


class SourceInfo(BaseModel):
    """source.toml."""

    model_config = ConfigDict(extra="allow")

    name: NonBlank  # display name, stored as the title; the key is the directory
    license: NonBlank
    citation: NonBlank
    url: str | None = None
    sha256: NonBlank  # of chunks.jsonl
    chunks: int = Field(gt=0)  # line count of chunks.jsonl
    embedding: EmbeddingInfo


class ChunkMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")  # stored whole

    source: str
    header: NonBlank
    title: NonBlank
    url: NonBlank


class Chunk(BaseModel):
    """One line of chunks.jsonl."""

    model_config = ConfigDict(extra="forbid")

    id: NonBlank
    text: NonBlank
    prev_id: str | None = None
    next_id: str | None = None
    metadata: ChunkMetadata


def validation_reason(exc: ValidationError) -> str:
    # Locations and messages only: str(exc) would echo the values.
    return "; ".join(
        f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
    )
