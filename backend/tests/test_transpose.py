"""transpose: the pure rewrite of an accepted **jazz text. Invented progressions."""

import re

import pytest

from jazzbot.charts.humdrum import QUALITIES, parse
from jazzbot.charts.transpose import Key, chart_key, parse_key, transpose

# Pitch classes written out here, so the test does not reuse the code's tables.
PITCH = {"C": 0, "D-": 1, "C#": 1, "D": 2, "E-": 3, "D#": 3, "E": 4, "F": 5, "F#": 6}
PITCH |= {"G-": 6, "G": 7, "A-": 8, "G#": 8, "A": 9, "B-": 10, "A#": 10, "B": 11}
PITCH |= {"C-": 11, "B#": 0, "E#": 5, "F-": 4}


def key(name: str) -> Key:
    k = parse_key(name)
    assert k is not None
    return k


def grid(key_line: str, *chords: str) -> str:
    """A **jazz chart with no references: one whole-note chord per 4/4 bar."""
    bars = "".join(f"1{c}\n=\n" for c in chords[:-1]) + f"1{chords[-1]}\n==\n"
    return f"**jazz\n*M4/4\n*{key_line}:\n{bars}*-\n"


def chords(text: str) -> list[str]:
    return [line[1:] for line in text.split("\n") if line[:1] == "1"]


C_CHART = grid("C", "C:maj7", "F#h7", "B-7", "E-o7")


@pytest.mark.parametrize(
    "target", ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
)
def test_every_note_moves_by_the_interval(target: str) -> None:
    text = grid("C", "C:maj7", "D-7", "F#h7", "A-7", "B-7/D", "E-o7")

    out = transpose(text, key("C"), key(target))

    shift = key(target).pitch
    for before, after in zip(chords(text), chords(out), strict=True):
        notes = re.compile(r"[A-G][-#]?")
        for a, b in zip(notes.findall(before), notes.findall(after), strict=True):
            assert (PITCH[b] - PITCH[a]) % 12 == shift
    assert parse(out, metadata=False).tonality == target


@pytest.mark.parametrize(
    ("target", "key_line", "expected"),
    [
        ("D", "*D:", ["D:maj7", "G#h7", "C7", "Fo7"]),
        ("Eb", "*E-:", ["E-:maj7", "Ah7", "D-7", "G-o7"]),
    ],
    ids=["sharps", "flats"],
)
def test_spelling_follows_the_target_key(
    target: str, key_line: str, expected: list[str]
) -> None:
    out = transpose(C_CHART, key("C"), key(target))

    assert chords(out) == expected
    assert key_line in out.split("\n")


@pytest.mark.parametrize(
    ("target", "key_line", "expected"),
    [
        ("Am", "*a:", ["A:min7", "E7", "G#o7"]),
        ("Dm", "*d:", ["D:min7", "A7", "C#o7"]),
    ],
)
def test_minor_keeps_its_leading_tone(
    target: str, key_line: str, expected: list[str]
) -> None:
    out = transpose(grid("c", "C:min7", "G7", "Bo7"), key("Cm"), key(target))

    assert chords(out) == expected
    assert key_line in out.split("\n")


def test_enharmonic_key_respells() -> None:
    out = transpose(grid("G-", "G-:maj7", "E-:min7", "D-7"), key("Gb"), key("F#"))

    assert chords(out) == ["F#:maj7", "D#:min7", "C#7"]
    assert "*F#:" in out.split("\n")


def test_same_key_leaves_the_chart_unchanged() -> None:
    assert transpose(C_CHART, key("C"), key("C")) == C_CHART


@pytest.mark.parametrize(
    ("chord", "expected"),
    [("C/E", "D/F#"), ("C:maj7(A:min7)", "D:maj7(B:min7)"), ("r", "r")],
    ids=["slash", "alternative", "no_chord"],
)
def test_bass_alternative_and_rest(chord: str, expected: str) -> None:
    assert chords(transpose(grid("C", chord), key("C"), key("D"))) == [expected]


def test_every_quality_is_copied() -> None:
    text = grid("C", *(f"C{quality}" for quality in QUALITIES))

    out = transpose(text, key("C"), key("D"))

    assert chords(out) == [f"D{quality}" for quality in QUALITIES]


# --- Keys ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("F#", "Gb", True),
        ("F#m", "Gbm", True),
        ("F#", "F#m", False),
        ("F", "Gb", False),
    ],
)
def test_same_key_is_same_pitch_and_mode(a: str, b: str, same: bool) -> None:
    assert key(a).same(key(b)) is same


def test_chart_key_is_the_key_line() -> None:
    chart = parse(grid("e-", "E-:min7"), metadata=False)

    assert chart_key(chart) == Key("Eb", minor=True)
    # The reader writes the contract's format: anything else is a bug, raised.
    with pytest.raises(ValueError, match="contract"):
        chart_key(chart.model_copy(update={"tonality": "??"}))
