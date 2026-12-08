"""Invented chart trees for the loader tests (CC0-1.0): sources, charts, files."""

from pathlib import Path


def write(path: Path, text: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def source(data: Path, folder: str, name: str, **extra: str) -> Path:
    """DATA/<folder>/source.toml with the three required keys, plus `extra`."""
    fields = {
        "name": name,
        "license": "CC0-1.0",
        "citation": "Invented for the tests",
    } | extra
    toml = "".join(f'{key} = "{value}"\n' for key, value in fields.items())
    write(data / folder / "source.toml", toml)
    return data / folder


def tune(title: str, *composers: str, key: str = "*C:") -> str:
    """A valid **jazz file: one title, its composers (one !!!COM each), two bars."""
    coms = "".join(f"!!!COM: {c}\n" for c in composers or ("Nobody, A.",))
    return f"!!!OTL: {title}\n{coms}**jazz\n*M4/4\n{key}\n1C\n=\n1G7\n==\n*-\n"


# Rejected by the reader at line 4 (the line after the spine): unknown interpretation.
BROKEN = "!!!OTL: Broken Tune\n!!!COM: Nobody, A.\n**jazz\n*Unknown\n*-\n"
