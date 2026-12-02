"""/ready against a real PostgreSQL, with the real lifespan, settings and driver.

Needs DB_HOST and the DB password (env or secret file); fails, never skips.
"""

import tomllib
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from jazzbot.main import app

pytestmark = pytest.mark.integration

PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"
VERSION = tomllib.loads(PYPROJECT.read_text())["project"]["version"]
COMMIT = "0123456789ab"


@pytest.fixture(autouse=True)
def git_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    # make exports the real SHA: pin it, so the exact bodies below hold everywhere.
    monkeypatch.setenv("GIT_SHA", COMMIT)


def get_ready() -> httpx.Response:
    # `with` runs the lifespan: settings and engine are built as in production.
    with TestClient(app) as client:
        return client.get("/ready")


def test_ready_with_real_database() -> None:
    response = get_ready()

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "version": VERSION, "commit": COMMIT}


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("DB_PORT", "1"),  # nothing listens there: the driver cannot connect
        ("DB_PASSWORD", "wrong-password"),  # the server rejects authentication
    ],
)
def test_unavailable_when_database_unreachable_or_rejects(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    response = get_ready()

    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "version": VERSION,
        "commit": COMMIT,
    }
