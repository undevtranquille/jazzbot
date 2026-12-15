"""Alembic environment: runs the migrations against the database the API uses."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

# Imported for their side effect: they register the tables on Base.metadata.
from jazzbot.charts import models  # noqa: F401
from jazzbot.config import Settings
from jazzbot.db import Base
from jazzbot.rag import models as rag_models  # noqa: F401

config = context.config
if config.config_file_name is not None:
    # Keep the loggers already set up (the test suite's, for instance).
    fileConfig(config.config_file_name, disable_existing_loggers=False)

if context.is_offline_mode():
    # Offline mode writes SQL without connecting, so it would skip the settings
    # and the real database: not supported.
    raise RuntimeError("offline migrations are not supported")

# Sync engine, same psycopg driver as the API. One run, one connection:
# NullPool, and a short timeout when the database is unreachable.
engine = create_engine(
    Settings().database_url,
    poolclass=NullPool,
    connect_args={"connect_timeout": 5},
)

with engine.connect() as connection:
    # compare_type: `alembic check` also reports a column whose type changed.
    context.configure(
        connection=connection,
        target_metadata=Base.metadata,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()
