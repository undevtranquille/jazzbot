"""Add the rag_source and rag_chunk tables: passages and their embeddings.

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

# The column type only (VECTOR(n)); the vector extension comes from 0001.
from jazzbot.rag.models import Vector

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

DIM = 1024  # written here, not imported: a revision must not change with the model


def upgrade() -> None:
    op.create_table(
        "rag_source",
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("license", sa.Text(), nullable=False),
        sa.Column("citation", sa.Text(), nullable=False),
        sa.Column("url", sa.Text(), nullable=True),
        sa.Column("sha256", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("doc_format", sa.Text(), nullable=False),
        sa.Column("query_format", sa.Text(), nullable=False),
        sa.Column("fingerprint", Vector(DIM), nullable=False),
        sa.Column(
            "ingested_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("name", name=op.f("pk_rag_source")),
    )
    op.create_table(
        "rag_chunk",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("metadata", JSONB(), nullable=False),
        sa.Column("embedding", Vector(DIM), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_rag_chunk")),
        sa.ForeignKeyConstraint(
            ["source"],
            ["rag_source.name"],
            name=op.f("fk_rag_chunk_source_rag_source"),
            ondelete="CASCADE",
        ),
    )
    # No vector index: an exact scan of tens of thousands of rows is fast, with perfect
    # recall. HNSW is one migration away when the table grows.
    op.create_index(op.f("ix_rag_chunk_source"), "rag_chunk", ["source"])


def downgrade() -> None:
    op.drop_index(op.f("ix_rag_chunk_source"), table_name="rag_chunk")
    op.drop_table("rag_chunk")
    op.drop_table("rag_source")
