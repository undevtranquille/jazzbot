"""Load **jazz charts into the jazz_sheet table.

    python -m jazzbot.charts.loader [--dry-run] DATA
    make load-dry           # validate DATA, no database (dev container)
    make load               # write DATA into the database (host, after make up)
    DATA=<dir> make load    # another directory than .data

Input
- DATA holds one directory per source: a source.toml and *.jazz files, sub-directories
  included. Hidden entries are skipped; other files are counted and skipped.
- source.toml: name, license and citation, required and not blank; other keys are
  allowed and unused. A directory without a valid one, or whose name an earlier
  directory uses, is refused.

Rows
- A chart is identified by its title, its composers and its source name: the same chart
  in two sources gives two rows.
- Within a source, a duplicate (same title and composers, ignoring case, Unicode form and
  spacing) keeps the first file in path order.
- Loading again updates changed rows in place: ids never change. A row whose file is
  gone is reported, never deleted. All sources are written in one transaction.

Output
- JSON log lines: load.source_rejected, load.rejected (file, line, reason),
  load.duplicate, load.missing, load.summary, load.failed.
- Exit code 0, even with refused sources or files. Exit code 1: DATA is not a directory,
  missing settings, an unreadable file or any database error; nothing is written.
"""

import argparse
import logging
import sys
import tomllib
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from sqlalchemy import Engine, create_engine, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import NullPool

from jazzbot import traces
from jazzbot.charts.humdrum import HumdrumError, parse
from jazzbot.charts.models import JazzSheet
from jazzbot.config import Settings


class SourceInfo(BaseModel):
    """source.toml: what the rows' source and license come from."""

    # Other keys are allowed, unused.
    model_config = ConfigDict(extra="allow")

    name: str
    license: str
    citation: str

    @field_validator("name", "license", "citation")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("blank")
        return value


@dataclass
class Summary:
    sources: int = 0
    sources_rejected: int = 0
    loaded: int = 0  # valid, distinct charts
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    rejected: int = 0  # files
    duplicates: int = 0
    ignored: int = 0  # files other than *.jazz
    missing: int = 0  # rows whose chart no file provides any more
    dry_run: bool = False


# Columns written from a file; id, title, composers and source identify the row.
_ROW_COLUMNS = ("year", "tonality", "time_signature", "license", "humdrum")


def _hidden(path: Path) -> bool:
    return any(part.startswith(".") for part in path.parts)


def _normalize(text: str) -> str:
    # For duplicate detection only: the database keeps the text as written.
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def _read_source(directory: Path) -> SourceInfo:
    """The directory's source.toml, or ValueError with a short reason."""
    toml = directory / "source.toml"
    if not toml.is_file():
        raise ValueError("no source.toml")
    try:
        with toml.open("rb") as file:
            return SourceInfo.model_validate(tomllib.load(file))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"invalid source.toml: {exc}") from None
    except UnicodeDecodeError:
        raise ValueError("invalid source.toml: not UTF-8") from None
    except ValidationError as exc:
        # Field names and messages only: str(exc) would also echo the values.
        fields = "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
        )
        raise ValueError(f"invalid source.toml: {fields}") from None


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8")  # strict: no replacement characters
    except UnicodeDecodeError as exc:
        line = raw[: exc.start].count(b"\n") + 1
        raise HumdrumError(line, "not UTF-8") from None


def _rows(
    source_dir: Path, info: SourceInfo, data: Path, summary: Summary
) -> list[dict[str, Any]]:
    """The source's valid, distinct charts as table rows, in sorted file order."""
    rows: list[dict[str, Any]] = []
    kept: dict[tuple[str, tuple[str, ...]], str] = {}  # normalized key -> file
    files = sorted(
        (
            p
            for p in source_dir.rglob("*")
            if p.is_file() and not _hidden(p.relative_to(data))
        ),
        key=lambda p: p.relative_to(data).as_posix(),
    )
    for path in files:
        name = path.relative_to(data).as_posix()
        if path.suffix != ".jazz":
            if path != source_dir / "source.toml":
                summary.ignored += 1
            continue
        try:
            text = _read_text(path)
            chart = parse(text)
        except HumdrumError as exc:
            summary.rejected += 1
            traces.emit(
                "load.rejected",
                logging.WARNING,
                file=name,
                line=exc.line,
                reason=exc.reason,
            )
            continue
        key = (_normalize(chart.title), tuple(sorted(map(_normalize, chart.composers))))
        if key in kept:
            summary.duplicates += 1
            traces.emit("load.duplicate", logging.WARNING, file=name, kept=kept[key])
            continue
        kept[key] = name
        rows.append(
            {
                "title": chart.title,
                "composers": "; ".join(chart.composers),
                "year": chart.year,
                "tonality": chart.tonality,
                "time_signature": chart.time_signature,
                "source": info.name,
                "license": info.license,
                "humdrum": text,
            }
        )
    return rows


def _write(
    engine: Engine, batches: list[tuple[str, list[dict[str, Any]]]], summary: Summary
) -> None:
    """Upsert every source's rows in one transaction: all of them or none."""
    table = JazzSheet.__table__
    with engine.begin() as conn:
        for source, rows in batches:
            existing = {
                (row.title, row.composers): row
                for row in conn.execute(select(table).where(table.c.source == source))
            }
            for row in rows:
                old = existing.pop((row["title"], row["composers"]), None)
                if old is not None and all(
                    getattr(old, c) == row[c] for c in _ROW_COLUMNS
                ):
                    summary.unchanged += 1
                    continue
                # Upsert on the unique key: an existing row is updated in place, so
                # its id never changes.
                statement = insert(JazzSheet).values(row)
                conn.execute(
                    statement.on_conflict_do_update(
                        index_elements=["title", "composers", "source"],
                        set_={c: statement.excluded[c] for c in _ROW_COLUMNS},
                    )
                )
                if old is None:
                    summary.inserted += 1
                else:
                    summary.updated += 1
            # Left over: rows no file of this source provides any more. Kept, reported.
            for old in existing.values():
                summary.missing += 1
                traces.emit(
                    "load.missing",
                    logging.WARNING,
                    source=source,
                    title=old.title,
                    composers=old.composers,
                )


def run(data: Path, engine: Engine | None) -> Summary:
    """Read DATA, then write it unless `engine` is None (the dry run: no connection)."""
    summary = Summary(dry_run=engine is None)
    batches: list[tuple[str, list[dict[str, Any]]]] = []
    names: set[str] = set()
    # Sorted everywhere: the same result, events in the same order, on every machine.
    for entry in sorted(data.iterdir(), key=lambda p: p.name):
        if entry.name.startswith("."):
            continue
        if not entry.is_dir():
            summary.ignored += 1
            continue
        try:
            info = _read_source(entry)
            # Same name twice: the second folder would overwrite the first one's rows.
            if info.name in names:
                raise ValueError("duplicate source name: an earlier directory uses it")
        except ValueError as exc:
            summary.sources_rejected += 1
            traces.emit(
                "load.source_rejected",
                logging.WARNING,
                directory=entry.name,
                reason=str(exc),
            )
            continue
        names.add(info.name)
        summary.sources += 1
        rows = _rows(entry, info, data, summary)
        summary.loaded += len(rows)
        batches.append((info.name, rows))
    if engine is not None:
        _write(engine, batches, summary)
    traces.emit("load.summary", **asdict(summary))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m jazzbot.charts.loader")
    parser.add_argument(
        "data", type=Path, help="chart directory (one folder per source)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="read and validate only; no database"
    )
    args = parser.parse_args(argv)
    if not args.data.is_dir():
        traces.emit("load.failed", logging.ERROR, error_type="NotADirectoryError")
        return 1
    engine = None
    try:
        if not args.dry_run:
            # Same engine as the migrations: sync, one connection, short timeout.
            engine = create_engine(
                Settings().database_url,
                poolclass=NullPool,
                connect_args={"connect_timeout": 5},
            )
        run(args.data, engine)
    # Missing settings (ValidationError), unreadable files (OSError), any database
    # error: all fatal. engine.begin() has already rolled the writes back.
    except (ValidationError, OSError, SQLAlchemyError) as exc:
        # The type only: a settings or database message may carry connection details.
        traces.emit("load.failed", logging.ERROR, error_type=type(exc).__name__)
        return 1
    finally:
        if engine is not None:
            engine.dispose()
    return 0


if __name__ == "__main__":
    traces.configure()
    sys.exit(main())
