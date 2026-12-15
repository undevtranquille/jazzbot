"""The schema migration against a real PostgreSQL: built from zero, enforced, reversible.

Runs on a scratch database created here and dropped afterwards, so the "from zero" run
starts with no extension and no table, and the dev database is never touched.
Needs the same settings as the API (DB_HOST, DB password); fails, never skips.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, Engine, create_engine, insert, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import NullPool

from jazzbot.charts.models import JazzSheet
from jazzbot.config import Settings

pytestmark = pytest.mark.integration

ALEMBIC_INI = Path(__file__).parents[1] / "alembic.ini"
SCRATCH_DB = "jazzbot_schema_test"
TABLES = ("jazz_sheet", "rag_source", "rag_chunk")

# Invented row that passes every constraint; each test changes one field.
VALID: dict[str, Any] = {
    "title": "Invented Tune",
    "composers": "A. Nobody",
    "year": None,
    "tonality": "Ab",
    "time_signature": "4/4",
    "source": "test",
    "license": "CC0-1.0",
    "humdrum": "**jazz\n*M4/4\n*A-:\n1A-7\n=\n1D-7\n==\n*-\n",
}


def alembic_config() -> Config:
    return Config(str(ALEMBIC_INI))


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
        command.upgrade(alembic_config(), "head")
        scratch = create_engine(Settings().database_url, poolclass=NullPool)
        yield scratch
        scratch.dispose()
    with admin.connect() as conn:
        conn.execute(text(f"DROP DATABASE {SCRATCH_DB} WITH (FORCE)"))
    admin.dispose()


@pytest.fixture
def conn(engine: Engine) -> Iterator[Connection]:
    # One transaction per test, rolled back: no row outlives its test.
    with engine.connect() as connection:
        transaction = connection.begin()
        yield connection
        transaction.rollback()


def insert_sheet(conn: Connection, **overrides: Any) -> None:
    conn.execute(insert(JazzSheet).values({**VALID, **overrides}))


def assert_rejected(conn: Connection, constraint: str, **overrides: Any) -> None:
    with pytest.raises(IntegrityError) as excinfo:
        insert_sheet(conn, **overrides)
    # The constraint that fired, not just any integrity error.
    assert excinfo.value.orig.diag.constraint_name == constraint  # type: ignore[union-attr]


def extensions(engine: Engine) -> set[str]:
    with engine.connect() as connection:
        return set(connection.scalars(text("SELECT extname FROM pg_extension")))


# --- From zero ---------------------------------------------------------------


def test_upgrade_from_empty_creates_schema(engine: Engine) -> None:
    assert {"pg_trgm", "vector"} <= extensions(engine)

    with engine.connect() as connection:
        version = connection.scalar(text("SELECT version_num FROM alembic_version"))
        columns = connection.execute(
            text(
                "SELECT column_name, data_type, is_nullable, is_identity"
                " FROM information_schema.columns"
                " WHERE table_name = 'jazz_sheet' ORDER BY ordinal_position"
            )
        ).all()
        constraints = {
            (name, kind)
            for name, kind in connection.execute(
                text(
                    "SELECT conname, contype FROM pg_constraint"
                    " WHERE conrelid = 'jazz_sheet'::regclass"
                )
            )
        }
        index = connection.scalar(
            text(
                "SELECT indexdef FROM pg_indexes"
                " WHERE indexname = 'ix_jazz_sheet_title_trgm'"
            )
        )

    assert version == "0002"
    assert [tuple(row) for row in columns] == [
        ("id", "bigint", "NO", "YES"),
        ("title", "text", "NO", "NO"),
        ("composers", "text", "NO", "NO"),
        ("year", "smallint", "YES", "NO"),
        ("tonality", "text", "NO", "NO"),
        ("time_signature", "text", "NO", "NO"),
        ("source", "text", "NO", "NO"),
        ("license", "text", "NO", "NO"),
        ("humdrum", "text", "NO", "NO"),
    ]
    assert constraints == {
        ("pk_jazz_sheet", "p"),
        ("uq_jazz_sheet_title_composers_source", "u"),
        ("ck_jazz_sheet_title_not_blank", "c"),
        ("ck_jazz_sheet_composers_not_blank", "c"),
        ("ck_jazz_sheet_source_not_blank", "c"),
        ("ck_jazz_sheet_license_not_blank", "c"),
        ("ck_jazz_sheet_humdrum_not_blank", "c"),
        ("ck_jazz_sheet_tonality_format", "c"),
        ("ck_jazz_sheet_time_signature_format", "c"),
        ("ck_jazz_sheet_year_range", "c"),
    }
    assert index is not None and "USING gin (title gin_trgm_ops)" in index


# --- Constraints -------------------------------------------------------------


@pytest.mark.parametrize("tonality", ["Ab", "F#m", "C"])
def test_tonality_accepted(conn: Connection, tonality: str) -> None:
    insert_sheet(conn, tonality=tonality)


@pytest.mark.parametrize("tonality", ["H", "Abmaj", ""])
def test_tonality_rejected(conn: Connection, tonality: str) -> None:
    assert_rejected(conn, "ck_jazz_sheet_tonality_format", tonality=tonality)


@pytest.mark.parametrize("time_signature", ["4/4", "3/4", "12/8"])
def test_time_signature_accepted(conn: Connection, time_signature: str) -> None:
    insert_sheet(conn, time_signature=time_signature)


@pytest.mark.parametrize("time_signature", ["4-4", "", "0/4", "4/0"])
def test_time_signature_rejected(conn: Connection, time_signature: str) -> None:
    assert_rejected(
        conn, "ck_jazz_sheet_time_signature_format", time_signature=time_signature
    )


@pytest.mark.parametrize("value", ["", "   "])
@pytest.mark.parametrize(
    "column", ["title", "composers", "source", "license", "humdrum"]
)
def test_blank_text_rejected(conn: Connection, column: str, value: str) -> None:
    assert_rejected(conn, f"ck_jazz_sheet_{column}_not_blank", **{column: value})


@pytest.mark.parametrize("year", [None, 1800, 1959, 2100])
def test_year_accepted(conn: Connection, year: int | None) -> None:
    insert_sheet(conn, year=year)


@pytest.mark.parametrize("year", [1799, 2101])
def test_year_rejected(conn: Connection, year: int) -> None:
    assert_rejected(conn, "ck_jazz_sheet_year_range", year=year)


def test_duplicate_title_composers_source_rejected(conn: Connection) -> None:
    insert_sheet(conn)
    assert_rejected(conn, "uq_jazz_sheet_title_composers_source")


def test_same_title_other_source_accepted(conn: Connection) -> None:
    # The key is the triple: the same tune may come from two sources.
    insert_sheet(conn)
    insert_sheet(conn, source="another test source")


# --- RAG tables (revision 0002) ---------------------------------------------


def test_rag_vectors_and_cascade(engine: Engine) -> None:
    with engine.connect() as connection:
        types = connection.execute(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute"
                " WHERE attname IN ('embedding', 'fingerprint')"
                " AND attrelid IN ('rag_chunk'::regclass, 'rag_source'::regclass)"
            )
        ).scalars()
        on_delete = connection.scalar(
            text(
                "SELECT confdeltype FROM pg_constraint"
                " WHERE conname = 'fk_rag_chunk_source_rag_source'"
            )
        )

    # The dimension is part of the type: a vector of another size is refused.
    assert sorted(types) == ["vector(1024)", "vector(1024)"]
    assert on_delete == "c"  # deleting a source deletes its chunks


# --- Migration round trip and model drift ------------------------------------


def test_downgrade_then_upgrade(engine: Engine) -> None:
    config = alembic_config()

    command.downgrade(config, "base")
    assert not set(TABLES) & set(inspect(engine).get_table_names())
    # Kept on purpose: other objects may depend on them.
    assert {"pg_trgm", "vector"} <= extensions(engine)

    command.upgrade(config, "head")
    assert set(TABLES) <= set(inspect(engine).get_table_names())


def test_model_matches_migration(engine: Engine) -> None:
    # Raises AutogenerateDiffsDetected if the model and the migrated schema differ.
    # Blind to CHECKs and extensions: the tests above cover those.
    command.check(alembic_config())
