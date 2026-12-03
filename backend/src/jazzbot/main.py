"""HTTP entry point of JazzBot."""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import partial
from importlib.metadata import version
from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse

from jazzbot import traces
from jazzbot.agent.agent import Agent
from jazzbot.agent.conversations import Conversations
from jazzbot.api import auth, chat
from jazzbot.config import Settings
from jazzbot.db import check_database, create_engine_from_settings
from jazzbot.llm.gateway import LLMGateway
from jazzbot.llm.profiles import LLMSettings, load_profile

logger = logging.getLogger(__name__)

# The installed package's version, which is pyproject.toml's: read once at import,
# it cannot change while the process runs.
VERSION = version("jazzbot")

# A no-argument coroutine that raises when the database is not usable.
DatabaseProbe = Callable[[], Awaitable[None]]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # First, so anything emitted while starting is already a JSON line on stdout.
    traces.configure()
    # Settings are read here, not at import time: importing the app (tests, tools)
    # needs no password, while starting it without one still fails fast.
    settings = Settings()
    # No try: a missing profile, key or prompt stops startup. Built before the
    # engine, so a failure leaves nothing to dispose.
    app.state.agent = Agent(LLMGateway(load_profile(LLMSettings())), [])
    app.state.conversations = Conversations()
    engine = create_engine_from_settings(settings)
    app.state.settings = settings
    app.state.engine = engine
    try:
        yield
    finally:
        await engine.dispose()


app = FastAPI(title="JazzBot", lifespan=lifespan)
# Versioned here, so probes and docs stay unversioned.
app.include_router(auth.router, prefix="/v1")
app.include_router(chat.router, prefix="/v1")


@app.middleware("http")
async def no_store(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    # A middleware, not a dependency: error responses must not be cached either.
    response = await call_next(request)
    if request.url.path.startswith("/v1/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_database_probe(request: Request) -> DatabaseProbe:
    # A dependency, so unit tests can swap the probe without touching the DB layer.
    return partial(check_database, request.app.state.engine)


@app.get("/health")
def health() -> dict[str, str]:
    # Liveness only: touches neither the DB nor the LLM, so the orchestrator
    # does not restart the service when an external dependency is slow.
    return {"status": "ok"}


@app.get("/ready")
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
