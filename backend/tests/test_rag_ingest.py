"""RAG ingestion without a database or network: input contract, refusals, dry run.

`run(data, engine=None, embedder=None)` is the dry run: it reads and validates only.
"""

import asyncio
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from llm_doubles import lines
from rag_doubles import HEADER, TEXTS, node, write_source

from jazzbot.rag.ingest import main, run
from jazzbot.rag.sources import read_source


def events(stream: io.StringIO, name: str) -> list[dict[str, Any]]:
    return [line for line in lines(stream) if line["event"] == name]


def test_read_valid_source(tmp_path: Path) -> None:
    source = read_source(write_source(tmp_path))

    assert source.name == "alpha"  # the directory, not the toml's display name
    assert [c.id for c in source.chunks] == ["alpha:1-0", "alpha:1-1", "alpha:1-2"]
    assert source.documents()[0] == f"{HEADER}\n{TEXTS[0]}"


def _without_header() -> list[dict[str, Any]]:
    bad = node("alpha", 0, TEXTS[0])
    del bad["metadata"]["header"]
    return [bad]


GOOD_LINE = json.dumps(node("alpha", 0, TEXTS[0]))

# Each case: how to break the source, and a word the reason must contain.
REFUSALS: dict[str, tuple[Callable[[Path], Path], str]] = {
    "no toml": (lambda d: _unlink(write_source(d), "source.toml"), "source.toml"),
    "no chunks": (lambda d: _unlink(write_source(d), "chunks.jsonl"), "chunks.jsonl"),
    **{
        f"blank {field}": (lambda d, f=field: write_source(d, **{f: " "}), field)
        for field in ("name", "license", "citation", "sha256")
    },
    "sha256 mismatch": (lambda d: write_source(d, sha256="0" * 64), "sha256"),
    "count mismatch": (lambda d: write_source(d, chunks=4), "chunks"),
    "dim": (lambda d: write_source(d, embedding={"dim": 768}), "dim"),
    "distance": (lambda d: write_source(d, embedding={"distance": "l2"}), "distance"),
    "doc_format": (
        lambda d: write_source(d, embedding={"doc_format": "{header}"}),
        "doc_format",
    ),
    "doc_format placeholder": (
        lambda d: write_source(d, embedding={"doc_format": "{foo} {text}"}),
        "doc_format",
    ),
    "query_format placeholder": (
        lambda d: write_source(d, embedding={"query_format": "{query} {0}"}),
        "query_format",
    ),
    "broken json": (lambda d: write_source(d, raw=f"{GOOD_LINE}\n{{x\n"), "line 2"),
    "no header": (lambda d: write_source(d, nodes=_without_header()), "header"),
    "blank text": (lambda d: write_source(d, nodes=[node("alpha", 0, "  ")]), "text"),
    "duplicate id": (
        lambda d: write_source(d, nodes=[node("alpha", 0, t) for t in TEXTS[:2]]),
        "duplicate id",
    ),
    "other source": (
        lambda d: write_source(d, nodes=[node("beta", 0, TEXTS[0])]),
        "source",
    ),
}


def _unlink(directory: Path, name: str) -> Path:
    (directory / name).unlink()
    return directory


@pytest.mark.parametrize("case", REFUSALS)
def test_source_refused_whole(tmp_path: Path, case: str) -> None:
    breaks, word = REFUSALS[case]

    with pytest.raises(ValueError, match=word):
        read_source(breaks(tmp_path))


def test_dry_run_keeps_valid_sources(tmp_path: Path, stream: io.StringIO) -> None:
    write_source(tmp_path, "alpha", sha256="0" * 64)
    write_source(tmp_path, "beta")
    write_source(tmp_path, ".hidden")

    summary = asyncio.run(run(tmp_path, engine=None, embedder=None))

    assert (summary.sources, summary.sources_rejected, summary.chunks) == (1, 1, 3)
    assert summary.dry_run
    [line] = events(stream, "ingest.source_rejected")
    assert line["directory"] == "alpha"


def test_main_missing_dir_exits_1(tmp_path: Path, stream: io.StringIO) -> None:
    assert main(["--dry-run", str(tmp_path / "missing")]) == 1

    [line] = events(stream, "ingest.failed")
    assert line["error_type"] == "NotADirectoryError"


def test_dry_run_reads_no_settings(
    tmp_path: Path, stream: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_source(tmp_path, "alpha", sha256="0" * 64)  # a refusal still exits 0
    write_source(tmp_path, "beta")
    # Invalid settings: the real run fails on them, before any connection or request.
    monkeypatch.setenv("DB_PORT", "not-a-port")
    monkeypatch.setenv("EMBED_BASE_URL", "not a url")

    assert main([str(tmp_path)]) == 1
    assert main(["--dry-run", str(tmp_path)]) == 0
