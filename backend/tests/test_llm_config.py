"""LLM configuration contract: explicit profile, fail fast, GDPR guard, no key leak."""

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from jazzbot.llm.profiles import LLMConfigError, LLMSettings, load_profile

# The real file, not a copy: the guards must hold on what ships.
CONFIG = Path(__file__).parents[1] / "config" / "llm.toml"
FAKE_KEY = "fake-llm-key-for-tests"


@pytest.fixture(autouse=True)
def clean_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The developer's shell or CI may export these: each test starts clean.
    for name in ("JAZZBOT_LLM_PROFILE", "LLM_CONFIG", "LLM_SECRETS_DIR"):
        monkeypatch.delenv(name, raising=False)


def settings(
    secrets: Path, profile: str, key: str | None = None, config: Path = CONFIG
) -> LLMSettings:
    # A tmp secrets dir keeps the test hermetic even if /run/secrets exists; the
    # key, when given, is a secret file as compose would mount it.
    if key is not None:
        (secrets / "llm_api_key").write_text(key)
    return LLMSettings(
        JAZZBOT_LLM_PROFILE=profile, llm_config=config, llm_secrets_dir=secrets
    )


def write_config(tmp_path: Path, api_key_secret: str) -> Path:
    config = tmp_path / "llm.toml"
    config.write_text(
        f'[profiles.custom]\nmock = false\nbase_url = "https://llm.invalid/v1"\n'
        f'model = "m"\ntimeout = 1.0\nmax_retries = 0\nlog_content = false\n'
        f'api_key_secret = "{api_key_secret}"\n'
    )
    return config


def test_missing_profile_fails_fast() -> None:
    with pytest.raises(ValidationError, match="JAZZBOT_LLM_PROFILE"):
        LLMSettings()


def test_profile_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JAZZBOT_LLM_PROFILE", "test")

    llm_settings = LLMSettings()

    assert llm_settings.profile == "test"
    assert llm_settings.llm_secrets_dir == Path("/run/secrets")


def test_unknown_profile_fails_with_the_known_ones(tmp_path: Path) -> None:
    with pytest.raises(LLMConfigError, match="'staging'.*dev, prod, test"):
        load_profile(settings(tmp_path, "staging"))


def test_test_profile_is_a_mock_and_needs_no_key(tmp_path: Path) -> None:
    profile = load_profile(settings(tmp_path, "test"))

    assert profile.name == "test"
    assert profile.mock is True
    assert profile.api_key is None


@pytest.mark.parametrize("name", ["dev", "prod"])
def test_real_profile_without_key_file_fails_clearly(tmp_path: Path, name: str) -> None:
    # Never a silent fallback to the mock: a real profile without its key stops,
    # and the message says which profile and which file.
    expected = f"'{name}'.*{re.escape(str(tmp_path / 'llm_api_key'))}"
    with pytest.raises(LLMConfigError, match=expected):
        load_profile(settings(tmp_path, name))


def test_directory_instead_of_key_file_fails_clearly(tmp_path: Path) -> None:
    # What compose leaves on the host when the secret file is missing: an empty
    # directory, mounted in its place. The error must name it, not IsADirectoryError.
    (tmp_path / "llm_api_key").mkdir()

    with pytest.raises(LLMConfigError, match=re.escape(str(tmp_path / "llm_api_key"))):
        load_profile(settings(tmp_path, "dev"))


def test_key_is_read_from_secrets_dir(tmp_path: Path) -> None:
    profile = load_profile(settings(tmp_path, "dev", key=FAKE_KEY + "\n"))

    assert profile.mock is False
    assert profile.api_key is not None
    # The trailing newline that `echo` or an editor adds is not part of the key.
    assert profile.api_key.get_secret_value() == FAKE_KEY


def test_key_never_appears_in_str_or_repr(tmp_path: Path) -> None:
    llm_settings = settings(tmp_path, "dev", key=FAKE_KEY)
    profile = load_profile(llm_settings)

    for text in (str(llm_settings), repr(llm_settings), str(profile), repr(profile)):
        assert FAKE_KEY not in text


@pytest.mark.parametrize("bad", ["../db_password", "/etc/passwd", "Groq-Key", ""])
def test_api_key_secret_must_be_a_plain_file_name(tmp_path: Path, bad: str) -> None:
    # A name, never a path: the config file cannot point outside the secrets dir.
    llm_settings = settings(tmp_path, "custom", config=write_config(tmp_path, bad))

    with pytest.raises(ValidationError, match="api_key_secret"):
        load_profile(llm_settings)


def test_a_new_provider_is_only_a_profile(tmp_path: Path) -> None:
    # An OpenAI-compatible provider needs a profile and its key file, no code.
    (tmp_path / "other_key").write_text(FAKE_KEY)
    config = write_config(tmp_path, "other_key")

    profile = load_profile(settings(tmp_path, "custom", config=config))

    assert profile.api_key is not None
    assert profile.api_key.get_secret_value() == FAKE_KEY


@pytest.mark.parametrize(
    ("name", "mock", "log_content"),
    [
        pytest.param("test", True, True, id="test"),
        pytest.param("dev", False, True, id="dev"),
        # GDPR guard: flipping prod's log_content in config/llm.toml must break the build.
        pytest.param("prod", False, False, id="prod"),
    ],
)
def test_shipped_profiles(
    tmp_path: Path, name: str, mock: bool, log_content: bool
) -> None:
    profile = load_profile(settings(tmp_path, name, key=FAKE_KEY))

    assert (profile.mock, profile.log_content) == (mock, log_content)


def test_a_profile_with_an_unknown_key_is_rejected(tmp_path: Path) -> None:
    # A typo such as "log_contents" must fail, not silently keep a default.
    config = tmp_path / "llm.toml"
    config.write_text(
        '[profiles.test]\nmock = true\nbase_url = "http://llm.mock.invalid/v1"\n'
        'model = "m"\ntimeout = 1.0\nmax_retries = 0\nlog_contents = true\n'
    )

    with pytest.raises(ValidationError, match="log_contents"):
        load_profile(settings(tmp_path, "test", config=config))


def test_real_profile_without_api_key_secret_fails(tmp_path: Path) -> None:
    # Not a mock and no key name: refuse rather than call the provider keyless.
    config = write_config(tmp_path, "x")
    config.write_text(config.read_text().replace('api_key_secret = "x"\n', ""))

    with pytest.raises(LLMConfigError, match="'custom' has no api_key_secret"):
        load_profile(settings(tmp_path, "custom", config=config))
