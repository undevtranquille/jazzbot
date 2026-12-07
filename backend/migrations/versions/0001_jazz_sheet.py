"""Add the jazz_sheet table and the pg_trgm and vector extensions.

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # pg_trgm: trigram index for fuzzy title search.
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    # vector: not used yet; the embeddings for retrieval will need it.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # Names written in full, as the model's naming convention renders them. op.f() marks
    # them final: otherwise Alembic applies the convention again (ck_jazz_sheet_ck_...).
    op.create_table(
        "jazz_sheet",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("composers", sa.Text(), nullable=False),
        sa.Column("year", sa.SmallInteger(), nullable=True),
        sa.Column("tonality", sa.Text(), nullable=False),
        sa.Column("time_signature", sa.Text(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("license", sa.Text(), nullable=False),
        sa.Column("humdrum", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_jazz_sheet")),
        sa.UniqueConstraint(
            "title",
            "composers",
            "source",
            name=op.f("uq_jazz_sheet_title_composers_source"),
        ),
        sa.CheckConstraint(
            "btrim(title) <> ''", name=op.f("ck_jazz_sheet_title_not_blank")
        ),
        sa.CheckConstraint(
            "btrim(composers) <> ''", name=op.f("ck_jazz_sheet_composers_not_blank")
        ),
        sa.CheckConstraint(
            "btrim(source) <> ''", name=op.f("ck_jazz_sheet_source_not_blank")
        ),
        sa.CheckConstraint(
            "btrim(license) <> ''", name=op.f("ck_jazz_sheet_license_not_blank")
        ),
        sa.CheckConstraint(
            "btrim(humdrum) <> ''", name=op.f("ck_jazz_sheet_humdrum_not_blank")
        ),
        sa.CheckConstraint(
            "tonality ~ '^[A-G][b#]?m?$'", name=op.f("ck_jazz_sheet_tonality_format")
        ),
        sa.CheckConstraint(
            "time_signature ~ '^[1-9][0-9]*/[1-9][0-9]*$'",
            name=op.f("ck_jazz_sheet_time_signature_format"),
        ),
        sa.CheckConstraint(
            "year IS NULL OR year BETWEEN 1800 AND 2100",
            name=op.f("ck_jazz_sheet_year_range"),
        ),
    )
    op.create_index(
        op.f("ix_jazz_sheet_title_trgm"),
        "jazz_sheet",
        ["title"],
        postgresql_using="gin",
        postgresql_ops={"title": "gin_trgm_ops"},
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_jazz_sheet_title_trgm"), table_name="jazz_sheet")
    op.drop_table("jazz_sheet")
    # The extensions stay: other objects in the database may depend on them.
