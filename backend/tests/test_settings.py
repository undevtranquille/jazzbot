"""Configuration contract: required password, where the secret comes from, no leaks."""

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from jazzbot.config import Settings

# Special characters that would break a URL built by string concatenation.
TRICKY_PASSWORD = "p@ss:/w#rd"


@pytest.fixture(autouse=True)
def clean_db_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The developer's shell, make or CI may export these variables: each test starts clean.
    for name in (
        "DB_HOST",
        "DB_PORT",
        "DB_NAME",
        "DB_USER",
        "DB_PASSWORD",
        "GIT_SHA",
        "EMBED_BASE_URL",
        "EMBED_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_missing_password_fails_fast(tmp_path: Path) -> None:
    # An empty secrets dir (tmp_path) keeps the test hermetic even if /run/secrets exists.
    with pytest.raises(ValidationError, match="db_password"):
        Settings(_secrets_dir=tmp_path)


def test_password_is_read_from_secrets_dir(tmp_path: Path) -> None:
    (tmp_path / "db_password").write_text("from-file")

    settings = Settings(_secrets_dir=tmp_path)

    assert settings.db_password.get_secret_value() == "from-file"


def test_database_url_is_built_from_fields(tmp_path: Path) -> None:
    settings = Settings(
        _secrets_dir=tmp_path,
        db_host="db.internal",
        db_port=6543,
        db_name="charts",
        db_user="bot",
        db_password=SecretStr(TRICKY_PASSWORD),
    )

    # The special characters come out percent-escaped.
    assert (
        settings.database_url.render_as_string(hide_password=False)
        == "postgresql+psycopg://bot:p%40ss%3A%2Fw%23rd@db.internal:6543/charts"
    )


def test_password_never_appears_in_str_or_repr(tmp_path: Path) -> None:
    settings = Settings(_secrets_dir=tmp_path, db_password=SecretStr(TRICKY_PASSWORD))

    for text in (str(settings), repr(settings), str(settings.database_url)):
        assert TRICKY_PASSWORD not in text


def test_git_sha_defaults_to_unknown(tmp_path: Path) -> None:
    # A plain `uv run uvicorn` or a docker build without the build arg: still starts.
    settings = Settings(_secrets_dir=tmp_path, db_password=SecretStr("x"))

    assert settings.git_sha == "unknown"


def test_git_sha_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GIT_SHA", "0123456789ab")

    settings = Settings(_secrets_dir=tmp_path, db_password=SecretStr("x"))

    assert settings.git_sha == "0123456789ab"


def test_embedding_key_requires_https(tmp_path: Path) -> None:
    (tmp_path / "db_password").write_text("from-file")
    (tmp_path / "embed_api_key").write_text("not-a-real-key")

    with pytest.raises(ValidationError, match="https") as excinfo:
        Settings(_secrets_dir=tmp_path, embed_base_url="http://embed.test/v1")
    assert "not-a-real-key" not in str(excinfo.value)

    settings = Settings(_secrets_dir=tmp_path, embed_base_url="https://embed.test/v1")
    assert settings.embed_api_key is not None
