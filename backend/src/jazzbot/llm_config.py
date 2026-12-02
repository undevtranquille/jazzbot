"""LLM profiles: config/llm.toml, chosen by JAZZBOT_LLM_PROFILE."""

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings


class LLMConfigError(Exception):
    """The LLM configuration cannot start: unknown profile or missing key."""


class LLMSettings(BaseSettings):
    # No default on purpose: a forgotten variable must stop startup, never pick
    # a provider (or the mock) behind the developer's back.
    profile: str = Field(validation_alias="JAZZBOT_LLM_PROFILE")
    # Relative to the working directory: `make test` and `make run` run in backend/.
    llm_config: Path = Path("config/llm.toml")
    # Same directory as the DB password: keys arrive as compose secrets.
    llm_secrets_dir: Path = Path("/run/secrets")


class Profile(BaseModel):
    # forbid: a typo in config/llm.toml fails instead of silently keeping a default.
    model_config = ConfigDict(extra="forbid", frozen=True)

    mock: bool
    base_url: str
    model: str
    timeout: float = Field(gt=0)  # seconds, passed to the SDK client
    max_retries: int = Field(ge=0)  # the SDK's own retries, no loop of ours
    log_content: bool
    # Optional request fields (output cap, reasoning models); None: not sent.
    max_completion_tokens: int | None = Field(default=None, gt=0)
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    # A file name in llm_secrets_dir, never a path: the pattern rules out "/" and "..".
    api_key_secret: str | None = Field(default=None, pattern=r"^[a-z0-9_]+$")


class ActiveProfile(Profile):
    """The profile chosen at startup, with its key (SecretStr: masked in repr)."""

    name: str
    api_key: SecretStr | None


class _ConfigFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profiles: dict[str, Profile]


def load_profile(settings: LLMSettings) -> ActiveProfile:
    """Read config/llm.toml and return the active profile, or fail fast."""
    with settings.llm_config.open("rb") as file:
        config = _ConfigFile.model_validate(tomllib.load(file))

    name = settings.profile
    if name not in config.profiles:
        known = ", ".join(sorted(config.profiles))
        raise LLMConfigError(f"unknown LLM profile {name!r} (known: {known})")
    profile = config.profiles[name]

    api_key = None
    if not profile.mock:
        # Never a fallback to the mock: a real profile without its key stops here.
        if profile.api_key_secret is None:
            raise LLMConfigError(f"LLM profile {name!r} has no api_key_secret")
        path = settings.llm_secrets_dir / profile.api_key_secret
        # is_file, not exists: compose mounts a directory when the host file is missing.
        if not path.is_file():
            raise LLMConfigError(
                f"LLM profile {name!r} needs its API key as a file: {path}"
            )
        # strip(): editors and `echo` add a trailing newline to the file.
        api_key = SecretStr(path.read_text().strip())
    return ActiveProfile(name=name, api_key=api_key, **profile.model_dump())
