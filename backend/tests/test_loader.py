"""The chart loader without a database: input contract, refusals, duplicates, summary.

`run(data, engine=None)` is the dry run: it reads and validates, and never connects.
"""

import io
import unicodedata
from pathlib import Path
from typing import Any

import pytest
from chart_doubles import BROKEN, source, tune, write
from llm_doubles import lines

from jazzbot.charts.loader import main, run


def events(stream: io.StringIO, name: str) -> list[dict[str, Any]]:
    return [line for line in lines(stream) if line["event"] == name]


def test_dry_run_summary(tmp_path: Path, stream: io.StringIO) -> None:
    alpha = source(tmp_path, "alpha", "Alpha Test Set")
    write(alpha / "one.jazz", tune("Tune One"))
    write(alpha / "sub" / "two.jazz", tune("Tune Two"))
    write(alpha / "zz-dup.jazz", tune("tune one"))
    write(alpha / "bad.jazz", BROKEN)
    write(alpha / "notes.txt", "not a chart")
    beta = source(tmp_path, "beta", "Beta Test Set")
    # The same tune in another source is not a duplicate.
    write(beta / "one.jazz", tune("Tune One"))
    write(tmp_path / "gamma" / "orphan.jazz", tune("Orphan"))  # no source.toml
    write(tmp_path / "README.txt", "top-level file")

    summary = run(tmp_path, engine=None)

    [line] = events(stream, "load.summary")
    expected = {
        "sources": 2,
        "sources_rejected": 1,
        "loaded": 3,
        "inserted": 0,
        "updated": 0,
        "unchanged": 0,
        "rejected": 1,
        "duplicates": 1,
        "ignored": 2,
        "missing": 0,
        "dry_run": True,
    }
    assert {key: line[key] for key in expected} == expected
    assert summary.loaded == 3


# --- Sources -----------------------------------------------------------------


def test_source_without_toml_rejected(tmp_path: Path, stream: io.StringIO) -> None:
    write(tmp_path / "gamma" / "a.jazz", tune("Tune One"))

    summary = run(tmp_path, engine=None)

    [line] = events(stream, "load.source_rejected")
    assert line["directory"] == "gamma"
    assert "source.toml" in line["reason"]
    assert (summary.sources, summary.sources_rejected, summary.loaded) == (0, 1, 0)


def test_invalid_toml_rejected(tmp_path: Path, stream: io.StringIO) -> None:
    write(tmp_path / "alpha" / "source.toml", 'name = "unterminated\n')
    write(tmp_path / "alpha" / "a.jazz", tune("Tune One"))

    summary = run(tmp_path, engine=None)

    [line] = events(stream, "load.source_rejected")
    assert line["directory"] == "alpha"
    assert "source.toml" in line["reason"]
    assert summary.loaded == 0


# One missing key (Pydantic's check), one blank key (ours).
@pytest.mark.parametrize(("key", "value"), [("name", None), ("citation", "   ")])
def test_missing_required_key_rejected(
    tmp_path: Path, stream: io.StringIO, key: str, value: str | None
) -> None:
    fields = {"name": "Alpha Test Set", "license": "CC0-1.0", "citation": "Invented"}
    if value is None:
        del fields[key]
    else:
        fields[key] = value
    toml = "".join(f'{k} = "{v}"\n' for k, v in fields.items())
    write(tmp_path / "alpha" / "source.toml", toml)
    write(tmp_path / "alpha" / "a.jazz", tune("Tune One"))

    summary = run(tmp_path, engine=None)

    [line] = events(stream, "load.source_rejected")
    assert key in line["reason"]
    assert summary.loaded == 0


def test_extra_toml_keys_allowed(tmp_path: Path, stream: io.StringIO) -> None:
    alpha = source(
        tmp_path,
        "alpha",
        "Alpha Test Set",
        url="https://docs.invalid/invented",
        sha256="0" * 64,
        edition="second",
    )
    write(alpha / "a.jazz", tune("Tune One"))

    summary = run(tmp_path, engine=None)

    assert events(stream, "load.source_rejected") == []
    assert (summary.sources, summary.loaded) == (1, 1)


def test_duplicate_source_name_rejected(tmp_path: Path, stream: io.StringIO) -> None:
    write(source(tmp_path, "alpha", "Same Name") / "a.jazz", tune("Tune One"))
    write(source(tmp_path, "beta", "Same Name") / "b.jazz", tune("Tune Two"))

    summary = run(tmp_path, engine=None)

    # Sorted: alpha comes first and keeps the name.
    [line] = events(stream, "load.source_rejected")
    assert line["directory"] == "beta"
    assert "duplicate source name" in line["reason"]
    assert (summary.sources, summary.sources_rejected, summary.loaded) == (1, 1, 1)


# --- Files -------------------------------------------------------------------


def test_hidden_entries_ignored_silently(tmp_path: Path, stream: io.StringIO) -> None:
    alpha = source(tmp_path, "alpha", "Alpha Test Set")
    write(alpha / "a.jazz", tune("Tune One"))
    write(alpha / ".git" / "objects" / "x.jazz", BROKEN)
    write(alpha / ".hidden.jazz", BROKEN)
    write(alpha / "sub" / ".notes.txt", "hidden")
    write(source(tmp_path, ".hidden-source", "Hidden") / "h.jazz", tune("Hidden"))
    write(tmp_path / ".DS_Store", "hidden")

    summary = run(tmp_path, engine=None)

    assert [line["event"] for line in lines(stream)] == ["load.summary"]
    assert (summary.sources, summary.loaded, summary.ignored) == (1, 1, 0)


def test_non_jazz_files_counted(tmp_path: Path, stream: io.StringIO) -> None:
    alpha = source(tmp_path, "alpha", "Alpha Test Set")
    write(alpha / "a.jazz", tune("Tune One"))
    write(alpha / "a.txt", "text")
    write(alpha / "deep" / "b.pdf", b"%PDF")
    write(tmp_path / "top.csv", "x")

    summary = run(tmp_path, engine=None)

    assert (summary.loaded, summary.ignored) == (1, 3)


def test_read_order_is_sorted(tmp_path: Path, stream: io.StringIO) -> None:
    # Created out of order: the events follow the sorted paths.
    beta = source(tmp_path, "beta", "Beta Test Set")
    write(beta / "a.jazz", BROKEN)
    alpha = source(tmp_path, "alpha", "Alpha Test Set")
    write(alpha / "b" / "2.jazz", BROKEN)
    write(alpha / "a.jazz", BROKEN)
    write(alpha / "b" / "10.jazz", BROKEN)

    run(tmp_path, engine=None)

    assert [line["file"] for line in events(stream, "load.rejected")] == [
        "alpha/a.jazz",
        "alpha/b/10.jazz",
        "alpha/b/2.jazz",
        "beta/a.jazz",
    ]


def test_duplicate_first_sorted_wins(tmp_path: Path, stream: io.StringIO) -> None:
    alpha = source(tmp_path, "alpha", "Alpha Test Set")
    nfc = unicodedata.normalize("NFC", "Café Tune")
    nfd = unicodedata.normalize("NFD", "café   TUNE")
    write(alpha / "a.jazz", tune(nfc, "Nobody, A.", "Someone, B."))
    # Same tune once normalized: case, spaces, Unicode form, composer order.
    write(alpha / "b.jazz", tune(nfd, "someone,  b.", "Nobody, A."))
    # Same title, another composer: another tune.
    write(alpha / "c.jazz", tune(nfc, "Other, C."))

    summary = run(tmp_path, engine=None)

    [line] = events(stream, "load.duplicate")
    assert (line["file"], line["kept"]) == ("alpha/b.jazz", "alpha/a.jazz")
    assert (summary.loaded, summary.duplicates) == (2, 1)


def test_rejected_file_does_not_stop_load(tmp_path: Path, stream: io.StringIO) -> None:
    alpha = source(tmp_path, "alpha", "Alpha Test Set")
    write(alpha / "a.jazz", BROKEN)
    write(alpha / "b.jazz", tune("Tune One"))

    summary = run(tmp_path, engine=None)

    [line] = events(stream, "load.rejected")
    assert (line["file"], line["line"]) == ("alpha/a.jazz", 4)
    assert "unknown interpretation" in line["reason"]
    assert (summary.loaded, summary.rejected) == (1, 1)


def test_non_utf8_rejected_with_line(tmp_path: Path, stream: io.StringIO) -> None:
    alpha = source(tmp_path, "alpha", "Alpha Test Set")
    write(alpha / "a.jazz", b"!!!OTL: Tune\n!!!COM: Nobody \xff\n**jazz\n")

    summary = run(tmp_path, engine=None)

    [line] = events(stream, "load.rejected")
    assert line["line"] == 2
    assert "UTF-8" in line["reason"]
    assert summary.rejected == 1


# --- Command line ------------------------------------------------------------


def test_main_missing_data_dir_exits_1(tmp_path: Path, stream: io.StringIO) -> None:
    assert main(["--dry-run", str(tmp_path / "missing")]) == 1

    [line] = events(stream, "load.failed")
    assert line["error_type"]


def test_main_dry_run_with_refusals_exits_0(
    tmp_path: Path, stream: io.StringIO
) -> None:
    alpha = source(tmp_path, "alpha", "Alpha Test Set")
    write(alpha / "a.jazz", BROKEN)
    write(tmp_path / "gamma" / "b.jazz", tune("Tune One"))

    assert main(["--dry-run", str(tmp_path)]) == 0
    [line] = events(stream, "load.summary")
    assert (line["rejected"], line["sources_rejected"]) == (1, 1)


def test_dry_run_reads_no_settings(
    tmp_path: Path, stream: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(source(tmp_path, "alpha", "Alpha Test Set") / "a.jazz", tune("Tune One"))
    # An invalid setting: reading the settings fails, before any connection.
    monkeypatch.setenv("DB_PORT", "not-a-port")

    assert main([str(tmp_path)]) == 1
    assert main(["--dry-run", str(tmp_path)]) == 0
