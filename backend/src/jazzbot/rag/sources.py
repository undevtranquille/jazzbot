"""Read one RAG source directory into a fully validated Source.

Any problem raises ValueError with a short reason, never a value from the files: the
whole source is refused, never indexed in part.
"""

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from jazzbot.rag.schema import Chunk, SourceInfo, validation_reason


@dataclass
class Source:
    name: str  # the directory: the key in rag_source
    info: SourceInfo
    chunks: list[Chunk]

    def documents(self) -> list[str]:
        """The texts to embed: doc_format applied (the header first, by default)."""
        fmt = self.info.embedding.doc_format
        return [fmt.format(header=c.metadata.header, text=c.text) for c in self.chunks]


def read_source(directory: Path) -> Source:
    """The directory's source, fully validated, or ValueError with a short reason."""
    toml, jsonl = directory / "source.toml", directory / "chunks.jsonl"
    for required in (toml, jsonl):
        if not required.is_file():
            raise ValueError(f"no {required.name}")
    info = _read_info(toml)
    lines = _read_lines(jsonl, info)
    return Source(directory.name, info, _parse_chunks(lines, directory.name))


def _read_info(path: Path) -> SourceInfo:
    try:
        return SourceInfo.model_validate(tomllib.loads(path.read_text("utf-8")))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"invalid source.toml: {type(exc).__name__}") from None
    except ValidationError as exc:
        raise ValueError(f"invalid source.toml: {validation_reason(exc)}") from None


def _read_lines(path: Path, info: SourceInfo) -> list[str]:
    """The lines of chunks.jsonl, once its checksum and line count match source.toml."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != info.sha256:
        raise ValueError("chunks.jsonl does not match the sha256 in source.toml")
    try:
        lines = raw.decode("utf-8").splitlines()  # strict: no replacement characters
    except UnicodeDecodeError:
        raise ValueError("chunks.jsonl is not UTF-8") from None
    if len(lines) != info.chunks:
        raise ValueError(f"chunks: {info.chunks} declared, {len(lines)} lines")
    return lines


def _parse_chunks(lines: list[str], source: str) -> list[Chunk]:
    """One Chunk per line, each belonging to `source`, with unique ids."""
    chunks: list[Chunk] = []
    ids: set[str] = set()
    for number, line in enumerate(lines, start=1):
        try:
            chunk = Chunk.model_validate_json(line)
        except ValidationError as exc:
            reason = validation_reason(exc)
            raise ValueError(f"chunks.jsonl line {number}: {reason}") from None
        if chunk.metadata.source != source:
            raise ValueError(f"line {number}: metadata.source is not the directory")
        if chunk.id in ids:
            raise ValueError(f"line {number}: duplicate id")
        ids.add(chunk.id)
        chunks.append(chunk)
    return chunks
