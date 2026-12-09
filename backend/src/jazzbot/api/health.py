"""GET /health (liveness) and GET /ready (database probe), with the build version."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from functools import partial
from importlib.metadata import version
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from jazzbot.config import Settings
from jazzbot.db import check_database

logger = logging.getLogger(__name__)

# The installed package's version, which is pyproject.toml's: read once at import,
# it cannot change while the process runs.
VERSION = version("jazzbot")

# A no-argument coroutine that raises when the database is not usable.
DatabaseProbe = Callable[[], Awaitable[None]]

router = APIRouter()


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_database_probe(request: Request) -> DatabaseProbe:
    # A dependency, so unit tests can swap the probe without touching the DB layer.
    return partial(check_database, request.app.state.engine)


@router.get("/health")
def health() -> dict[str, str]:
    # Liveness only: touches neither the DB nor the LLM, so the orchestrator
    # does not restart the service when an external dependency is slow.
    return {"status": "ok"}


@router.get("/ready")
async def ready(
    settings: Annotated[Settings, Depends(get_settings)],
    probe: Annotated[DatabaseProbe, Depends(get_database_probe)],
) -> JSONResponse:
    # In both bodies: when the service is unavailable, it tells which build failed.
    build = {"version": VERSION, "commit": settings.git_sha}
    try:
        async with asyncio.timeout(settings.ready_timeout):
            await probe()
    except Exception as exc:  # noqa: BLE001
        # Any failure means not ready; a narrower catch would let one escape as a 500.
        # Type only: driver messages carry host and user.
        logger.warning("database not ready: %s", type(exc).__name__)
        # Fixed body, no error detail: the endpoint is public.
        return JSONResponse(status_code=503, content={"status": "unavailable", **build})
    return JSONResponse({"status": "ready", **build})
