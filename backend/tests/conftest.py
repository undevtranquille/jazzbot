"""Suite-wide fixtures: mock LLM profile, captured traces, empty conversations, a
fresh Node limit."""

import asyncio
import io
from collections.abc import Iterator
from pathlib import Path

import pytest

from jazzbot import traces
from jazzbot.api.conversations import Conversations
from jazzbot.harmony import engine
from jazzbot.llm.profiles import ActiveProfile, LLMSettings, load_profile
from jazzbot.main import app

CONFIG = Path(__file__).parents[1] / "config" / "llm.toml"


@pytest.fixture(autouse=True)
def llm_test_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    # No default, and the dev container does not export it: the suite sets it.
    monkeypatch.setenv("JAZZBOT_LLM_PROFILE", "test")


@pytest.fixture
def stream() -> Iterator[io.StringIO]:
    buffer = io.StringIO()
    traces.configure(buffer)
    yield buffer
    traces.configure()  # back to stdout for the other tests


@pytest.fixture
def profile(tmp_path: Path) -> ActiveProfile:
    return load_profile(
        LLMSettings(
            JAZZBOT_LLM_PROFILE="test", llm_config=CONFIG, llm_secrets_dir=tmp_path
        )
    )


class Clock:
    """Simulated seconds: a test moves `now` forward instead of waiting."""

    now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture(autouse=True)
def conversations(clock: Clock) -> Iterator[None]:
    # What the lifespan builds. The app is module-global: each test starts empty.
    app.state.conversations = Conversations(clock)
    yield
    del app.state.conversations


@pytest.fixture(autouse=True)
def node_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    # A semaphore is bound to the first event loop it waits in, and each test runs
    # its own loop: a module-global one would fail the next test that waits on it.
    monkeypatch.setattr(engine, "_NODES", asyncio.Semaphore(engine.MAX_NODES))
