"""Database access: the tables' base class, async engine factory and readiness probe."""

from sqlalchemy import MetaData, text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from jazzbot.config import Settings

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


def create_engine_from_settings(settings: Settings) -> AsyncEngine:
    # The engine is lazy: no connection is opened here, so the API can start
    # (and /health can answer) even when the database is down.
    return create_async_engine(
        settings.database_url,
        # Fail fast: wait 5 s for a free connection, not SQLAlchemy's 30 s.
        max_overflow=5,
        pool_timeout=5,
        # After a DB restart, one probe fails instead of a stale connection later.
        pool_pre_ping=True,
        # Bounds the TCP/auth handshake to 2 s; psycopg passes it to libpq.
        connect_args={"connect_timeout": 2},
    )


async def check_database(engine: AsyncEngine) -> None:
    """Raise if the database cannot run a trivial query."""
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
