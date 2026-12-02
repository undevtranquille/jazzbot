"""One version for the monorepo: the backend and the frontend files agree."""

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[2]


def test_backend_and_frontend_versions_are_equal() -> None:
    # make release writes both; this catches a hand edit of only one of them.
    pyproject = tomllib.loads((ROOT / "backend" / "pyproject.toml").read_text())
    package = json.loads((ROOT / "frontend" / "package.json").read_text())

    assert pyproject["project"]["version"] == package["version"]
