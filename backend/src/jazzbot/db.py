"""Database access: async engine factory and readiness probe."""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from jazzbot.config import Settings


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
