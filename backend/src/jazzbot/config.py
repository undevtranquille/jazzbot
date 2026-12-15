"""Application settings, read from the environment and from secret files."""

from typing import Self

from pydantic import AnyHttpUrl, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    # No env prefix: it would also rename the secret file (<prefix>db_password).
    # Env vars override secret files; a missing secrets_dir only warns.
    model_config = SettingsConfigDict(secrets_dir="/run/secrets")

    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "jazzbot"
    db_user: str = "jazzbot"
    # Only secret value: no default, so startup fails fast when it is missing.
    db_password: SecretStr
    ready_timeout: float = 2.0  # seconds, upper bound for the /ready probe
    # The commit this build comes from, shown by /ready. Public, so a plain setting:
    # make exports it, the image gets it as a build arg; elsewhere it stays "unknown".
    git_sha: str = "unknown"
    # OTLP/HTTP endpoint of Phoenix, not a secret; unset (tests, CI, prod): tracing off.
    otlp_traces_endpoint: AnyHttpUrl | None = None
    trace_project: str = "dev"  # the Phoenix project the spans land in
    # Embedding server, OpenAI embeddings format. Default: Ollama on the Docker host;
    # any compatible server or provider works (changing it means a re-ingest).
    embed_base_url: AnyHttpUrl = AnyHttpUrl("http://host.docker.internal:11434/v1")
    embed_model: str = "bge-m3"
    embed_timeout: float = 120.0  # seconds per request: a batch, or a cold model load
    # Secret file, only for a provider that needs a key; a local server takes none.
    embed_api_key: SecretStr | None = None

    @model_validator(mode="after")
    def key_needs_https(self) -> Self:
        # A key in a header over plain HTTP would cross the network readable. Field names
        # only in the message: never the key.
        if self.embed_api_key is not None and self.embed_base_url.scheme != "https":
            raise ValueError("embed_api_key requires an https embed_base_url")
        return self

    @property
    def database_url(self) -> URL:
        # A plain property, not a computed_field, so it never shows up in repr or dumps.
        # URL.create escapes special characters, and str(url) masks the password.
        return URL.create(
            "postgresql+psycopg",
            username=self.db_user,
            password=self.db_password.get_secret_value(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )
