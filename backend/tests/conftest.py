"""Suite-wide fixtures: the mock LLM profile, and a stream that captures traces."""

import io
from collections.abc import Iterator
from pathlib import Path

import pytest

from jazzbot import traces
from jazzbot.llm_config import ActiveProfile, LLMSettings, load_profile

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
