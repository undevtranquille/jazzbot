"""The chart loader against a real PostgreSQL: upsert, stable ids, missing rows, rollback.

Runs on a scratch database created and migrated here, dropped afterwards: the dev
database is never touched. Needs the same settings as the API; fails, never skips.
"""

import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from chart_doubles import source, tune, write
from llm_doubles import lines
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.pool import NullPool

from jazzbot.charts.loader import main, run
from jazzbot.config import Settings

pytestmark = pytest.mark.integration

ALEMBIC_INI = Path(__file__).parents[1] / "alembic.ini"
SCRATCH_DB = "jazzbot_loader_test"
# Created by no fixture: a database that does not exist.
MISSING_DB = "jazzbot_loader_missing"


@pytest.fixture(scope="module")
def engine() -> Iterator[Engine]:
    # CREATE/DROP DATABASE cannot run inside a transaction: autocommit.
    admin = create_engine(
        Settings().database_url, isolation_level="AUTOCOMMIT", poolclass=NullPool
    )
    with admin.connect() as conn:
        # FORCE: a run that crashed may have left sessions open on it.
        conn.execute(text(f"DROP DATABASE IF EXISTS {SCRATCH_DB} WITH (FORCE)"))
        conn.execute(text(f"CREATE DATABASE {SCRATCH_DB}"))
    # env.py reads Settings too: DB_NAME points Alembic at the scratch database.
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DB_NAME", SCRATCH_DB)
        command.upgrade(Config(str(ALEMBIC_INI)), "head")
        scratch = create_engine(Settings().database_url, poolclass=NullPool)
        yield scratch
        scratch.dispose()
    with admin.connect() as conn:
        conn.execute(text(f"DROP DATABASE {SCRATCH_DB} WITH (FORCE)"))
    admin.dispose()


@pytest.fixture(autouse=True)
def empty_table(engine: Engine) -> None:
    # The loader commits its own transaction: each test starts from an empty table.
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE jazz_sheet RESTART IDENTITY"))


def rows(engine: Engine) -> dict[tuple[str, str], dict[str, Any]]:
    """Every row, keyed by (title, source)."""
    with engine.connect() as conn:
        result = conn.execute(text("SELECT * FROM jazz_sheet")).mappings()
        return {(r["title"], r["source"]): dict(r) for r in result}


def charts(data: Path) -> None:
    """Two invented sources; one tune is in both."""
    alpha = source(data, "alpha", "Alpha Test Set")
    write(alpha / "one.jazz", tune("The Tune One", "Nobody, A.", "Someone, B."))
    write(alpha / "sub" / "two.jazz", tune("Tune Two", key="*a:"))
    beta = source(data, "beta", "Beta Test Set", license="CC-BY-4.0")
    write(beta / "one.jazz", tune("The Tune One", "Nobody, A.", "Someone, B."))


def test_load_writes_rows(tmp_path: Path, engine: Engine) -> None:
    charts(tmp_path)

    summary = run(tmp_path, engine)

    table = rows(engine)
    assert set(table) == {
        ("The Tune One", "Alpha Test Set"),
        ("Tune Two", "Alpha Test Set"),
        ("The Tune One", "Beta Test Set"),
    }
    one = table[("The Tune One", "Alpha Test Set")]
    assert one["composers"] == "Nobody, A.; Someone, B."
    assert (one["tonality"], one["time_signature"], one["year"]) == ("C", "4/4", None)
    assert one["license"] == "CC0-1.0"
    assert one["humdrum"] == (tmp_path / "alpha" / "one.jazz").read_text("utf-8")
    assert table[("The Tune One", "Beta Test Set")]["license"] == "CC-BY-4.0"
    assert table[("Tune Two", "Alpha Test Set")]["tonality"] == "Am"
    assert (summary.loaded, summary.inserted, summary.dry_run) == (3, 3, False)


def test_reload_identical_keeps_ids(tmp_path: Path, engine: Engine) -> None:
    charts(tmp_path)
    run(tmp_path, engine)
    before = rows(engine)

    summary = run(tmp_path, engine)

    assert rows(engine) == before
    assert (summary.inserted, summary.updated, summary.unchanged) == (0, 0, 3)


def test_modified_file_updates_same_id(tmp_path: Path, engine: Engine) -> None:
    charts(tmp_path)
    run(tmp_path, engine)
    before = rows(engine)[("Tune Two", "Alpha Test Set")]
    changed = tune("Tune Two", key="*D:")
    write(tmp_path / "alpha" / "sub" / "two.jazz", changed)

    summary = run(tmp_path, engine)

    after = rows(engine)[("Tune Two", "Alpha Test Set")]
    assert after["id"] == before["id"]
    assert (after["tonality"], after["humdrum"]) == ("D", changed)
    assert (summary.inserted, summary.updated, summary.unchanged) == (0, 1, 2)


def test_removed_file_reported_row_kept(
    tmp_path: Path, engine: Engine, stream: io.StringIO
) -> None:
    charts(tmp_path)
    run(tmp_path, engine)
    before = rows(engine)
    (tmp_path / "alpha" / "sub" / "two.jazz").unlink()

    summary = run(tmp_path, engine)

    assert rows(engine) == before
    assert summary.missing == 1
    [line] = [x for x in lines(stream) if x["event"] == "load.missing"]
    assert (line["source"], line["title"], line["composers"]) == (
        "Alpha Test Set",
        "Tune Two",
        "Nobody, A.",
    )


def test_main_loads_into_the_configured_database(
    tmp_path: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    charts(tmp_path)
    monkeypatch.setenv("DB_NAME", SCRATCH_DB)

    assert main([str(tmp_path)]) == 0
    assert len(rows(engine)) == 3


def test_database_error_rolls_back_everything(
    tmp_path: Path,
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
    stream: io.StringIO,
) -> None:
    charts(tmp_path)
    # A trigger fails the second insert: the first must not survive it.
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE FUNCTION fail_on_tune_two() RETURNS trigger AS $$"
                " BEGIN IF NEW.title = 'Tune Two' THEN"
                " RAISE EXCEPTION 'invented failure'; END IF; RETURN NEW; END"
                " $$ LANGUAGE plpgsql"
            )
        )
        conn.execute(
            text(
                "CREATE TRIGGER fail_on_tune_two BEFORE INSERT ON jazz_sheet"
                " FOR EACH ROW EXECUTE FUNCTION fail_on_tune_two()"
            )
        )
    monkeypatch.setenv("DB_NAME", SCRATCH_DB)
    try:
        assert main([str(tmp_path)]) == 1
    finally:
        with engine.begin() as conn:
            conn.execute(text("DROP TRIGGER fail_on_tune_two ON jazz_sheet"))
            conn.execute(text("DROP FUNCTION fail_on_tune_two()"))

    assert rows(engine) == {}
    [line] = [x for x in lines(stream) if x["event"] == "load.failed"]
    # The exception type only: a database message may carry connection details.
    envelope = {"ts", "level", "event", "conversation_id", "run_id", "step"}
    assert set(line) - envelope == {"error_type"}
    assert "invented failure" not in stream.getvalue()


def test_unreachable_database_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: io.StringIO
) -> None:
    charts(tmp_path)
    monkeypatch.setenv("DB_NAME", MISSING_DB)

    assert main([str(tmp_path)]) == 1
    [line] = [x for x in lines(stream) if x["event"] == "load.failed"]
    assert line["error_type"]
