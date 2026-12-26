"""HTTP entry point of JazzBot."""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response

from jazzbot import telemetry, traces
from jazzbot.agent.agent import Agent
from jazzbot.agent.tools.analyze_chart import build_analyze_chart
from jazzbot.agent.tools.find_tune import build_find_tune
from jazzbot.agent.tools.get_chart import build_get_chart
from jazzbot.agent.tools.search_docs import build_search_docs
from jazzbot.agent.tools.transpose_chart import build_transpose_chart
from jazzbot.api import auth, chat, health
from jazzbot.api.conversations import Conversations
from jazzbot.config import Settings
from jazzbot.db import create_engine_from_settings
from jazzbot.llm.gateway import LLMGateway
from jazzbot.llm.profiles import LLMSettings, load_profile
from jazzbot.rag.embedder import build_embedder
from jazzbot.rag.models import DIM


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # First, so anything emitted while starting is already a JSON line on stdout.
    traces.configure()
    # Settings are read here, not at import time: importing the app (tests, tools)
    # needs no password, while starting it without one still fails fast.
    settings = Settings()
    engine = create_engine_from_settings(settings)
    app.state.settings = settings
    app.state.engine = engine
    # No request until search_docs runs: startup never waits on the embedding server.
    embedder = build_embedder(settings, DIM)
    provider = None
    try:
        # A missing profile, key or prompt still stops startup; the engine is
        # disposed on the way out.
        profile = load_profile(LLMSettings())
        # Before the first LLM call: the instrumentation patches the SDK.
        provider = telemetry.from_settings(settings, log_content=profile.log_content)
        tools = [
            build_find_tune(engine),
            build_get_chart(engine),
            build_transpose_chart(engine),
            build_analyze_chart(engine),
            build_search_docs(engine, embedder, log_content=profile.log_content),
        ]
        app.state.agent = Agent(LLMGateway(profile), tools)
        app.state.conversations = Conversations()
        yield
    finally:
        telemetry.stop(provider)
        await embedder.aclose()
        await engine.dispose()


app = FastAPI(title="JazzBot", lifespan=lifespan)
# Versioned here, so probes and docs stay unversioned.
app.include_router(auth.router, prefix="/v1")
app.include_router(chat.router, prefix="/v1")
app.include_router(health.router)


@app.middleware("http")
async def no_store(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    # A middleware, not a dependency: error responses must not be cached either.
    response = await call_next(request)
    if request.url.path.startswith("/v1/"):
        response.headers["Cache-Control"] = "no-store"
    return response
