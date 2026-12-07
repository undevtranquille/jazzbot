"""Database tables, mirrored exactly by the migrations in backend/migrations.

`alembic check` (an integration test) fails if the two drift apart.
"""

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Identity,
    Index,
    MetaData,
    SmallInteger,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Stable, predictable constraint names: a later migration can drop or alter a
# constraint by name, and the database's names match the model's.
NAMING_CONVENTION = {
    "pk": "pk_%(table_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "ix": "ix_%(table_name)s_%(column_0_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class JazzSheet(Base):
    """One lead sheet: its metadata and its chart in Humdrum **jazz."""

    __tablename__ = "jazz_sheet"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    composers: Mapped[str] = mapped_column(Text)
    year: Mapped[int | None] = mapped_column(SmallInteger)
    tonality: Mapped[str] = mapped_column(Text)
    time_signature: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(Text)
    license: Mapped[str] = mapped_column(Text)
    humdrum: Mapped[str] = mapped_column(Text)

    __table_args__ = (
        # The same tune may come from several sources, once per source.
        UniqueConstraint("title", "composers", "source"),
        # btrim: a value made only of spaces counts as empty.
        CheckConstraint("btrim(title) <> ''", name="title_not_blank"),
        CheckConstraint("btrim(composers) <> ''", name="composers_not_blank"),
        CheckConstraint("btrim(source) <> ''", name="source_not_blank"),
        CheckConstraint("btrim(license) <> ''", name="license_not_blank"),
        CheckConstraint("btrim(humdrum) <> ''", name="humdrum_not_blank"),
        # A root A-G, an optional flat or sharp, an optional m for minor: Ab, F#m.
        CheckConstraint("tonality ~ '^[A-G][b#]?m?$'", name="tonality_format"),
        # Two positive integers: 4/4, 12/8; never 0/4.
        CheckConstraint(
            "time_signature ~ '^[1-9][0-9]*/[1-9][0-9]*$'",
            name="time_signature_format",
        ),
        CheckConstraint(
            "year IS NULL OR year BETWEEN 1800 AND 2100", name="year_range"
        ),
        # Trigram index: fuzzy title search (similarity, ILIKE) without a full scan.
        Index(
            "ix_jazz_sheet_title_trgm",
            "title",
            postgresql_using="gin",
            postgresql_ops={"title": "gin_trgm_ops"},
        ),
    )
