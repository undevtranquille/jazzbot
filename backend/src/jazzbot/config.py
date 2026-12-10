"""Application settings, read from the environment and from secret files."""

from pydantic import AnyHttpUrl, SecretStr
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
    # OTLP/HTTP traces endpoint (Phoenix in the dev stack). Not a secret. Unset (tests,
    # CI, prod): no tracer provider, no instrumentation, no network.
    otlp_traces_endpoint: AnyHttpUrl | None = None
    # The Phoenix project the spans land in; eval will use its own.
    trace_project: str = "dev"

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
