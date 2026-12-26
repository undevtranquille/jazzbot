"""harmony.adapter: a chart the reader accepted, as tonal's input. Invented charts.

Pure tests: no tonal here. The played order itself is tested in test_humdrum.py
(unfold); that tonal reads every symbol with our notes, against the real library.
"""

import pytest

from jazzbot.charts.humdrum import QUALITIES, Chart, Chord, parse
from jazzbot.harmony.adapter import TONAL_QUALITY, played, played_size, symbol


def chart(*body: str, meter: str = "*M4/4") -> Chart:
    """A chart in C with no references; `body` ends with its own "==" line."""
    text = "\n".join(["**jazz", meter, "*C:", *body, "*-"]) + "\n"
    return parse(text, metadata=False)


def first(token: str) -> Chord:
    """The one chord of a one-bar chart."""
    return chart(token, "==").parts[0].measures[0].chords[0]


# --- Symbols -----------------------------------------------------------------


def test_every_quality_has_a_tonal_writing() -> None:
    # A quality added to the reader without a tonal writing fails here.
    assert TONAL_QUALITY.keys() == QUALITIES.keys()


@pytest.mark.parametrize("quality", sorted(QUALITIES))
def test_symbol_is_root_quality_bass_in_tonal_spelling(quality: str) -> None:
    # tonal reads "-" as minor and does not know ":": B-7 would be B minor 7.
    assert not {"-", ":"} & set(TONAL_QUALITY[quality])
    assert symbol(first(f"1B-{quality}/E-")) == f"Bb{TONAL_QUALITY[quality]}/Eb"


def test_writings_tonal_spells_otherwise() -> None:
    # tonal's names, chosen over aliases it also reads; 7b13sus would lose its fifth.
    renamed = {":min7": "m7", "h7": "m7b5", "o7": "dim7", ":min:maj7": "mMaj7"}
    renamed |= {"": "", "7sus": "7sus4", "7b13sus": "7sus4b13"}  # "": root alone
    assert {q: TONAL_QUALITY[q] for q in renamed} == renamed


# --- Played order and time ---------------------------------------------------


def test_bar_counts_as_played_measure_as_written() -> None:
    out = played(chart("*>[A,B,A]", "*>A", "1C", "=", "*>B", "1F", "=="))

    assert [(p.section, p.value, p.bar, p.measure) for p in out] == [
        ("A", "C", 1, 1),
        ("B", "F", 2, 2),
        ("A", "C", 3, 1),
    ]
    # tonal reads a repeated bar number as the same bar, and weighs its chord less.
    assert out[2].as_tonal()["bar"] == 3


def test_tonal_input_keeps_exact_time() -> None:
    # 6%1 is a sixth of a whole note (two thirds of a quarter), 4%5 five quarters;
    # the meter changes from 3/4 to 6/4. A rest is tonal's no-chord.
    out = played(
        chart(
            "6%1C", "6%1D", "6%1r", "4E:min7", "=",
            "*M6/4", "4D:min7", "4%5G7", "==",
            meter="*M3/4",
        )
    )  # fmt: skip

    assert [p.as_tonal() for p in out] == [
        {"value": "C", "duration": [2, 3], "bar": 1},
        {"value": "D", "duration": [2, 3], "bar": 1},
        {"value": "N.C.", "duration": [2, 3], "bar": 1},
        {"value": "Em7", "duration": [1, 1], "bar": 1},
        {"value": "Dm7", "duration": [1, 1], "bar": 2},
        {"value": "G7", "duration": [5, 1], "bar": 2},
    ]
    assert {p.section for p in out} == {None}  # no labels: one unnamed part


# --- What tonal does not take ------------------------------------------------


def test_alternatives_and_fermatas_stay_on_the_source_chord() -> None:
    out = played(chart("2C(A-7)", "2G7;", "=="))

    assert [p.value for p in out] == ["C", "G7"]
    # Kept on the chord, so the tool can report what tonal did not see.
    alternative = out[0].chord.alternative
    assert alternative is not None and symbol(alternative) == "Ab7"  # not A minor
    assert out[1].chord.fermata


def test_played_size_counts_what_played_unfolds() -> None:
    # A section list repeating a two-chord section: six chords played, from one bar.
    chart = parse(
        "**jazz\n*>[A,A,A]\n*>A\n*M4/4\n*C:\n2C\n2G7\n==\n*-\n", metadata=False
    )

    assert played_size(chart) == len(played(chart)) == 6
