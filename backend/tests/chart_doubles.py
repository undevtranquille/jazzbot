"""Invented charts for the tests (CC0-1.0): sources, charts, files."""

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


# References the reader does not use and comments, before, inside and after the spine.
ANNOTATED = """\
!!!OTL: Aaaa Bbbb
!!!COM1: Cccc, D.
!!!COM2: Eeee, F.
!!!ODT: 1999
!!!ENC: Gggg, H.
!! invented for the tests
**jazz
*M3/4
*e-:
*>[A,B,A]
*>A
2.E-:min7
=
4A-7
4G-:maj7
4B7sus
=
!! second section
*>B
2.Fh7
=
2.D7#9
==
*-
!!!RDF: none
"""

# ANNOTATED with only its title, composer and year references.
STRIPPED = """\
!!!OTL: Aaaa Bbbb
!!!COM1: Cccc, D.
!!!COM2: Eeee, F.
!!!ODT: 1999
**jazz
*M3/4
*e-:
*>[A,B,A]
*>A
2.E-:min7
=
4A-7
4G-:maj7
4B7sus
=
*>B
2.Fh7
=
2.D7#9
==
*-
"""
