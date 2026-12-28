"""The **jazz reader: it accepts the notation its module specifies, and nothing else.

Every sheet here is invented for the tests (CC0-1.0).
"""

import re
from fractions import Fraction
from itertools import combinations

import pytest
from chart_doubles import ANNOTATED, STRIPPED, tune

from jazzbot.charts.humdrum import (
    QUALITIES,
    Chord,
    HumdrumError,
    Measure,
    Part,
    parse,
    strip_extras,
    unfold,
)

HEAD = "!!!OTL: Invented Tune\n!!!COM: Nobody, A.\n!!!ODT: 1999\n"


def jazz(*data: str, head: str = HEAD, meter: str = "*M4/4", key: str = "*A-:") -> str:
    """A file around `data`: three reference records, the spine, meter, key, *-.

    The first `data` line is line 7; `data` ends with its own last barline.
    """
    return head + f"**jazz\n{meter}\n{key}\n" + "".join(f"{d}\n" for d in data) + "*-\n"


def rejected(text: str) -> HumdrumError:
    with pytest.raises(HumdrumError) as excinfo:
        parse(text)
    return excinfo.value


def bars(*chords: str) -> list[str]:
    """One whole-note chord per bar, a barline after each, the last one ==."""
    lines: list[str] = []
    for chord in chords:
        lines += [f"1{chord}", "="]
    lines[-1] = "=="
    return lines


# --- The quality table -------------------------------------------------------


# MusicXML's chord kinds that jazz uses, as degrees: the vocabulary has a writing for
# each. Left out: the classical kinds (Neapolitan, augmented sixths, Tristan), pedal,
# power, and major-11th.
MUSICXML_KINDS = {
    "major": "1 3 5", "minor": "1 b3 5", "augmented": "1 3 #5",
    "diminished": "1 b3 b5", "dominant": "1 3 5 b7", "major-seventh": "1 3 5 7",
    "minor-seventh": "1 b3 5 b7", "diminished-seventh": "1 b3 b5 bb7",
    "augmented-seventh": "1 3 #5 b7", "half-diminished": "1 b3 b5 b7",
    "major-minor": "1 b3 5 7", "major-sixth": "1 3 5 6", "minor-sixth": "1 b3 5 6",
    "dominant-ninth": "1 3 5 b7 9", "major-ninth": "1 3 5 7 9",
    "minor-ninth": "1 b3 5 b7 9", "dominant-11th": "1 3 5 b7 9 11",
    "minor-11th": "1 b3 5 b7 9 11", "dominant-13th": "1 3 5 b7 9 13",
    "major-13th": "1 3 5 7 9 13", "minor-13th": "1 b3 5 b7 9 13",
    "suspended-second": "1 2 5", "suspended-fourth": "1 4 5",
}  # fmt: skip


@pytest.mark.parametrize("kind", sorted(MUSICXML_KINDS))
def test_vocabulary_covers_musicxml_kinds(kind: str) -> None:
    assert set(MUSICXML_KINDS[kind].split()) in [set(d) for d in QUALITIES.values()]


def test_qualities_injective() -> None:
    # One writing per meaning: two writings never share their degrees.
    for (a, da), (b, db) in combinations(QUALITIES.items(), 2):
        assert set(da) != set(db), (a, b)


# Base, extension, alterations, suffixes: the order the module's writing rules state.
_WRITING = re.compile(
    r"(?P<base>:min|o|\+|h)?(?P<ext>6|69|7|9|11|13|:maj7|:maj9|:maj13)?"
    r"(?P<alts>(?:[b#](?:5|6|9|11|13))*)(?:alt)?(?:sus2?)?(?:add(?:3|9))?"
)
_RANK = {"9": 0, "5": 1, "6": 2, "11": 3, "13": 4}


@pytest.mark.parametrize("quality", sorted(QUALITIES))
def test_quality_follows_writing_rules(quality: str) -> None:
    # ":" right before each maj or min, and nowhere else.
    assert re.sub(r":(maj|min)", "", quality).count(":") == 0
    assert re.search(r"(?<!:)(maj|min)", quality) is None
    # maj always has an extension.
    assert re.search(r"maj(?!\d)", quality) is None
    # An alteration never starts a quality.
    assert not quality.startswith(("b", "#"))
    match = _WRITING.fullmatch(quality)
    assert match is not None
    alts = re.findall(r"([b#])(\d+)", match["alts"])
    if alts:
        assert match["base"] or match["ext"]
    keys = [(_RANK[degree], accidental == "#") for accidental, degree in alts]
    assert keys == sorted(set(keys))  # in order, none twice


def bass_for(root: str) -> str:
    return "E-" if root != "E-" else "D"


@pytest.mark.parametrize("quality", sorted(QUALITIES))
def test_every_root_quality_and_bass_reads_back(quality: str) -> None:
    # The split is never ambiguous: no quality starts with "-" or "#".
    for letter in "ABCDEFG":
        for root in (letter, letter + "-", letter + "#"):
            spelled = root.replace("-", "b")
            for bass in (None, bass_for(root)):
                token = f"1{root}{quality}" + (f"/{bass}" if bass else "")
                [part] = parse(jazz(token, "==")).parts
                chord = part.measures[0].chords[0]
                assert (chord.text, chord.root, chord.quality) == (
                    token,
                    spelled,
                    quality,
                )
                assert chord.bass == (bass.replace("-", "b") if bass else None)


# One or two writings per broken rule. Not "-7": "1C-7" is C flat seven, a valid chord.
@pytest.mark.parametrize(
    "quality",
    [
        "min6", "maj9",  # ":" missing before min or maj
        ":9", "7:sus",  # ":" not before min or maj
        ":maj", ":min:maj",  # maj without an extension
        "b9", "b13",  # an alteration first
        "7#9b9", "7b5b9",  # alterations out of order
        "aug",  # an unknown word
        "\u0394" + "7",  # an unknown symbol: delta
    ],
)  # fmt: skip
def test_unlisted_writings_rejected(quality: str) -> None:
    error = rejected(jazz(f"1C{quality}", "=="))

    assert error.line == 7
    assert "unknown chord quality" in error.reason or "unknown token" in error.reason


# --- Valid sheets ------------------------------------------------------------


def test_minimal_blues() -> None:
    # Title, composer, meter, key, twelve bars: no label, no list, no comment.
    head = "!!!OTL: Invented Blues\n!!!COM: Nobody, A.\n"
    body = bars("F7", "B-7", "F7", "F7", "B-7", "B-7", "F7", "D7", "G:min7", "C7")
    body[-1] = "="
    body += ["2F7", "2D7", "=", "2G:min7", "2C7", "=="]
    chart = parse(jazz(*body, head=head, key="*F:"))

    assert (chart.title, chart.composers, chart.year) == (
        "Invented Blues",
        ["Nobody, A."],
        None,
    )
    assert (chart.tonality, chart.time_signature, chart.part_order) == ("F", "4/4", [])
    [part] = chart.parts
    assert part.label is None
    assert [m.number for m in part.measures] == list(range(1, 13))
    assert [m.double_bar for m in part.measures] == [False] * 11 + [True]


def test_minimal_sheet() -> None:
    chart = parse(jazz("2A-:maj7", "2F:min7/C", "=", "1B-7", "=="))

    assert chart.title == "Invented Tune"
    assert chart.composers == ["Nobody, A."]
    assert chart.year == 1999
    assert chart.tonality == "Ab"
    assert chart.time_signature == "4/4"
    assert chart.part_order == []
    assert chart.parts == [
        Part(
            label=None,
            measures=[
                Measure(
                    number=1,
                    time_signature="4/4",
                    double_bar=False,
                    chords=[
                        Chord(
                            beat=Fraction(0),
                            duration=Fraction(2),
                            text="2A-:maj7",
                            root="Ab",
                            quality=":maj7",
                        ),
                        Chord(
                            beat=Fraction(2),
                            duration=Fraction(2),
                            text="2F:min7/C",
                            root="F",
                            quality=":min7",
                            bass="C",
                        ),
                    ],
                ),
                Measure(
                    number=2,
                    time_signature="4/4",
                    double_bar=True,
                    chords=[
                        Chord(
                            beat=Fraction(0),
                            duration=Fraction(4),
                            text="1B-7",
                            root="Bb",
                            quality="7",
                        )
                    ],
                ),
            ],
        )
    ]


def test_invented_waltz() -> None:
    # Written from the module docstring alone: it must be accepted as is.
    text = """\
!!!OTL: Invented Waltz
!!!COM: Nobody, A.
!!!ODT: 2024
**jazz
*M3/4
*E-:
*>[A,ToCod,N1,A,ToCod,N2,B,A,ToCod,Coda]
*>A
2.E-:maj7
=
2.C7b9
=
2.F:min7
=
2.B-7alt
=
*>ToCod
2.G:min7
=
2.C7#9#5
=
*>N1
2.F:min7
=
2B-7
4B-7/A-
=
*>N2
2.F:min7
=
2.E-6
==
*>B
2.A-:maj7#11
=
2.D-9
=
2.Gh7
=
2.C7b9(G-7)
=
2.Fo7
=
2.B-13
==
*>Coda
2.E-69
=
*M4/4
1E-:maj7;
==
*-
"""
    chart = parse(text)

    assert (chart.tonality, chart.time_signature) == ("Eb", "3/4")
    assert chart.part_order == [
        "A", "ToCod", "N1", "A", "ToCod", "N2", "B", "A", "ToCod", "Coda"
    ]  # fmt: skip
    assert [(p.label, len(p.measures)) for p in chart.parts] == [
        ("A", 4),
        ("ToCod", 2),
        ("N1", 2),
        ("N2", 2),
        ("B", 6),
        ("Coda", 2),
    ]
    a, _, n1, _, b, coda = chart.parts
    assert [m.time_signature for m in coda.measures] == ["3/4", "4/4"]
    assert (a.measures[3].chords[0].root, a.measures[3].chords[0].quality) == (
        "Bb",
        "7alt",
    )
    bass = n1.measures[1].chords[1]
    assert (bass.root, bass.quality, bass.bass, bass.beat) == ("Bb", "7", "Ab", 2)
    alternative = b.measures[3].chords[0].alternative
    assert alternative is not None
    assert (alternative.root, alternative.quality) == ("Gb", "7")
    assert coda.measures[1].chords[0].fermata


def test_title_kept_as_written() -> None:
    head = "!!!OTL: Invented Tune, The\n!!!COM: Nobody, A.\n"
    assert parse(jazz("1C", "==", head=head)).title == "Invented Tune, The"


@pytest.mark.parametrize(
    ("key", "tonality"),
    [("*A-:", "Ab"), ("*a:", "Am"), ("*F#:", "F#"), ("*b-:", "Bbm"), ("*C:", "C")],
)
def test_tonality(key: str, tonality: str) -> None:
    assert parse(jazz("1C", "==", key=key)).tonality == tonality


def test_flat_is_never_minor() -> None:
    [part] = parse(jazz("2B-7", "2E-", "==")).parts
    seventh, triad = part.measures[0].chords

    assert (seventh.root, seventh.quality) == ("Bb", "7")
    assert (triad.root, triad.quality) == ("Eb", "")


def test_durations_beats_and_meter_changes() -> None:
    chart = parse(
        jazz(
            "2.C", "8C7", "8C", "=",
            "*M3/4", "2C", "4C", "=",
            "*M6/4", "1.C", "=",
            "*M5/4", "4%5C", "=",
            "*M5/8", "8%5C", "=",
            "*M3/8", "8.C", "8.C", "==",
        )
    )  # fmt: skip

    assert chart.time_signature == "4/4"
    [part] = chart.parts
    assert [m.time_signature for m in part.measures] == [
        "4/4",
        "3/4",
        "6/4",
        "5/4",
        "5/8",
        "3/8",
    ]
    # Beats and durations in quarter notes.
    assert [[(c.beat, c.duration) for c in m.chords] for m in part.measures] == [
        [(0, 3), (3, Fraction(1, 2)), (Fraction(7, 2), Fraction(1, 2))],
        [(0, 2), (2, 1)],
        [(0, 6)],
        [(0, 5)],
        [(0, Fraction(5, 2))],
        [(0, Fraction(3, 4)), (Fraction(3, 4), Fraction(3, 4))],
    ]


def test_rest() -> None:
    [part] = parse(jazz("1r", "==")).parts
    [rest] = part.measures[0].chords

    assert rest == Chord(
        beat=Fraction(0), duration=Fraction(4), text="1r", root=None, quality=None
    )


def test_alternative_bass_and_fermata() -> None:
    [part] = parse(jazz("2C7/E(G:min7/D);", "2C", "==")).parts
    chord = part.measures[0].chords[0]

    assert (chord.root, chord.quality, chord.bass, chord.fermata) == (
        "C",
        "7",
        "E",
        True,
    )
    assert chord.alternative == Chord(
        beat=Fraction(0),
        duration=Fraction(2),
        text="G:min7/D",
        root="G",
        quality=":min7",
        bass="D",
    )


def test_flat_spelling_in_the_alternative() -> None:
    # Roots and basses: test_every_root_quality_and_bass_reads_back.
    [part] = parse(jazz("1B-:min7/E-(D-7/A-)", "==")).parts
    alternative = part.measures[0].chords[0].alternative

    assert alternative is not None
    assert (alternative.root, alternative.bass) == ("Db", "Ab")


def test_parts_and_order() -> None:
    chart = parse(jazz("*>[A,B,A]", "*>A", "1C", "=", "1D", "=", "*>B", "1E", "=="))

    assert chart.part_order == ["A", "B", "A"]
    assert [p.label for p in chart.parts] == ["A", "B"]
    # Measure numbers run through the whole file.
    assert [[m.number for m in p.measures] for p in chart.parts] == [[1, 2], [3]]


def test_repeated_endings_and_empty_ending_on_a_label() -> None:
    chart = parse(
        jazz(
            "*>[A,N1,A,N2,S,N1,S,N2]",
            "*>A", "1C", "=",
            "*>N1", "1G7", "=",
            "*>N2", "*>S", "1F", "=",  # N2 is empty: it names S as the ending
            "*>N1", "1C7", "=",
            "*>N2", "1F", "==",
        )
    )  # fmt: skip

    assert chart.part_order == ["A", "N1", "A", "N2", "S", "N1", "S", "N2"]
    assert [(p.label, len(p.measures)) for p in chart.parts] == [
        ("A", 1),
        ("N1", 1),
        ("N2", 0),
        ("S", 1),
        ("N1", 1),
        ("N2", 1),
    ]


def test_ending_after_a_marker() -> None:
    # A marker between a section and its ending is skipped: N1 and N2 belong to A.
    chart = parse(
        jazz(
            "*>[A,ToCod,N1,A,ToCod,N2,Coda]",
            "*>A", "1C", "=",
            "*>ToCod", "1D", "=",
            "*>N1", "1E", "=",
            "*>N2", "1F", "=",
            "*>Coda", "1G", "==",
        )
    )  # fmt: skip

    assert chart.part_order == ["A", "ToCod", "N1", "A", "ToCod", "N2", "Coda"]
    assert [p.label for p in chart.parts] == ["A", "ToCod", "N1", "N2", "Coda"]


def test_markers_may_be_empty() -> None:
    chart = parse(
        jazz(
            "*>[Sign,A,ToCod,B,Coda]",
            "*>Sign", "*>A", "1C", "=",
            "*>ToCod", "*>B", "1D", "=",
            "*>Coda", "1E", "==",
        )
    )  # fmt: skip

    assert [(p.label, len(p.measures)) for p in chart.parts] == [
        ("Sign", 0),
        ("A", 1),
        ("ToCod", 0),
        ("B", 1),
        ("Coda", 1),
    ]


@pytest.mark.parametrize(
    ("data", "played"),
    [
        # No labels: the one part, as written.
        (bars("C", "D"), "-:C -:D"),
        (["*>[A,B,A]", "*>A", "1C", "=", "*>B", "1F", "=="], "A:C B:F A:C"),
        (
            # Each ending is the first of its name after its section: the second N1
            # is the one after S. N2 is empty: S, right after it, is the ending.
            [
                "*>[A,N1,A,N2,S,N1,S,N2]",
                "*>A", "1C", "=",
                "*>N1", "1G7", "=",
                "*>N2", "*>S", "1F", "=",
                "*>N1", "1C7", "=",
                "*>N2", "1B-", "==",
            ],
            "A:C N1:G7 A:C S:F N1:C7 S:F N2:B-",
        ),
        (
            # Markers are played where the list puts them, and skipped to find an
            # ending's section: ToCod stands after the endings in the file.
            [
                "*>[Sign,A,ToCod,N1,A,ToCod,N2,Coda]",
                "*>Sign", "*>A", "1C", "=",
                "*>N1", "1E", "=",
                "*>N2", "1F", "=",
                "*>ToCod", "1D", "=",
                "*>Coda", "1G", "==",
            ],
            "A:C ToCod:D N1:E A:C ToCod:D N2:F Coda:G",
        ),
    ],
    ids=["no-labels", "repeat", "endings", "markers"],
)  # fmt: skip
def test_unfold_plays_the_section_list(data: list[str], played: str) -> None:
    parts = unfold(parse(jazz(*data)))

    chords = [
        f"{part.label or '-'}:{chord.text[1:]}"  # the text without its duration
        for part in parts
        for measure in part.measures
        for chord in measure.chords
    ]
    assert " ".join(chords) == played


@pytest.mark.parametrize("label", ["A", "M9", "O", "Z12", "Intro", "Verse", "Outro"])
def test_label_forms(label: str) -> None:
    chart = parse(jazz(f"*>[{label}]", f"*>{label}", "1C", "=="))
    assert chart.part_order == [label]


def test_preamble_order_free() -> None:
    text = HEAD + "**jazz\n*>[A]\n*C:\n*>A\n*M3/4\n2.C\n==\n*-\n"
    chart = parse(text)

    assert (chart.tonality, chart.time_signature, chart.part_order) == (
        "C",
        "3/4",
        ["A"],
    )


def test_references_anywhere_outside_the_spine() -> None:
    head = "!!!ENC: Someone, B.\n!!!COM: Nobody, A.\n!!!OTL: Invented Tune\n"
    text = jazz("1C", "==", head=head) + "!!!ODT: 2001\n!!!RDF**jazz: invented\n"
    chart = parse(text)

    assert (chart.title, chart.composers, chart.year) == (
        "Invented Tune",
        ["Nobody, A."],
        2001,
    )


def test_global_comments_and_trailing_blank_lines() -> None:
    head = "!! a global comment\n" + HEAD
    text = jazz("!! inside the spine", "1C", "!! another one", "==", head=head)
    text += "!!!EEV: invented\n!! after the end\n\n\n"

    assert parse(text).title == "Invented Tune"


def test_plain_and_numbered_com_in_file_order() -> None:
    head = (
        "!!!OTL: Invented Tune\n!!!COM: Zed, B.\n!!!ODT: 1999\n"
        "!!!COM2: Abel, C.\n!!!COM2: Doe, D.\n"
    )

    assert parse(jazz("1C", "==", head=head)).composers == [
        "Zed, B.",
        "Abel, C.",
        "Doe, D.",
    ]


@pytest.mark.parametrize(("odt", "year"), [("1800", 1800), ("2100", 2100)])
def test_year_in_range(odt: str, year: int) -> None:
    head = f"!!!OTL: Invented Tune\n!!!COM: Nobody, A.\n!!!ODT: {odt}\n"
    assert parse(jazz("1C", "==", head=head)).year == year


def test_year_absent_is_none() -> None:
    head = "!!!OTL: Invented Tune\n!!!COM: Nobody, A.\n"
    assert parse(jazz("1C", "==", head=head)).year is None


# --- Refusals ----------------------------------------------------------------


@pytest.mark.parametrize("odt", ["1799", "2101", "19xx", "c. 1950"])
def test_year_unreadable_or_out_of_range(odt: str) -> None:
    head = f"!!!OTL: Invented Tune\n!!!COM: Nobody, A.\n!!!ODT: {odt}\n"
    error = rejected(jazz("1C", "==", head=head))

    assert (error.line, "year" in error.reason) == (3, True)


def test_two_years_rejected() -> None:
    error = rejected(jazz("1C", "==", head=HEAD + "!!!ODT: 2000\n"))

    assert (error.line, "year" in error.reason) == (4, True)


@pytest.mark.parametrize(
    "reference",
    [
        "!!!OTL Invented Tune",
        "!!!OTL:Invented Tune",
        "!!!OTL:  Invented Tune",
        "!!!OTL:\tInvented Tune",
        "!!!OTL: Invented Tune ",
        "!!!OTL: ",
        "!!!OTL:",
        "!!!: Invented Tune",
    ],
)
def test_malformed_reference(reference: str) -> None:
    error = rejected(jazz("1C", "==", head=f"{reference}\n!!!COM: Nobody, A.\n"))

    assert (error.line, "reference record" in error.reason) == (1, True)


@pytest.mark.parametrize(
    ("data", "line", "reason"),
    [
        # Lines and comments
        (["1C", "! a local comment", "=="], 8, "local comment"),
        (["1C", "!!!EEV: invented", "=="], 8, "reference inside the spine"),
        (["1C", "", "=="], 8, "blank line"),
        (["1C", "=", "1C\t1D", "=="], 9, "tab"),
        (["1C", "**jazz"], 8, "spine"),
        # Interpretations
        (["*Unknown"], 7, "unknown interpretation"),
        (["*H:"], 7, "unknown interpretation"),
        (["*M3/x"], 7, "time signature"),
        (["*M3/4", "2.C", "=="], 7, "a second time signature"),
        (["1C", "=", "*M3/4", "*M2/4", "2C", "=="], 10, "a second time signature"),
        (["2C", "*M2/4", "2C", "=="], 8, "time signature change only at a bar start"),
        (["1C", "=", "*M4/4", "1C", "=="], 9, "unchanged time signature"),
        (["*C:", "1C", "=="], 7, "a second key"),
        (["1C", "=", "*C:", "1C", "=="], 9, "a second key"),
        # Barlines and bars
        (["=", "1C", "=="], 7, "barline before the first chord"),
        (["1C", "=", "=", "1C", "=="], 9, "two barlines"),
        (["1C", "==", "1C"], 9, "after the last barline"),
        (["1C", "="], 8, "last barline must be =="),
        (["1C"], 8, "no barline"),
        (["1C", "==", "*M3/4"], 10, "*- must come right after =="),
        (["1C", "=:|!"], 8, "barline"),
        (["1C", "=3"], 8, "barline"),
        (["2.C", "=="], 8, "bar sums to 3/4, expected 4/4"),
        (["1C", "4C", "=="], 9, "bar sums to 5/4, expected 4/4"),
        (["1C", "=", "*M3/4", "1C", "=="], 11, "bar sums to 1, expected 3/4"),
        # Sections
        (["*>1k"], 7, "bad section label"),
        (["*>Bridge"], 7, "bad section label"),
        (["*>a"], 7, "bad section label"),
        (["*>N"], 7, "bad section label"),
        (["*>N0"], 7, "bad section label"),
        (["*>N1x"], 7, "bad section label"),
        (["*>A-"], 7, "bad section label"),
        (["*>[A,B]", "*>A", "2C", "*>B", "2C", "=="], 10, "label only at a bar start"),
        (["*>[A]", "*>A", "1C", "=", "*>A", "1C", "=="], 11, "label A repeated"),
        (["*>[A,B]", "*>A", "*>B", "1C", "=="], 8, "section A is empty"),
        (
            ["*>[A,N1,Sign,B]", "*>A", "1C", "=", "*>N1", "*>Sign", "*>B", "1C", "=="],
            11,
            "section N1 is empty",
        ),
        (["*>[A,]"], 7, "bad section list"),
        (["*>[A,N]"], 7, "bad section list"),
        (["*>[A]", "*>[A]", "*>A", "1C", "=="], 8, "a second section list"),
        (["1C", "=", "*>[A]", "*>A", "1C", "=="], 9, "section list after the first chord"),
        (["*>A", "1C", "=="], 7, "no section list"),
        (["*>[A,B]", "*>A", "1C", "=="], 7, "section B is listed but absent"),
        (["*>[A]", "*>A", "1C", "=", "*>B", "1C", "=="], 11, "section B is not in the list"),
        (["*>[A]", "1C", "=", "*>A", "1C", "=="], 8, "chord outside a section"),
        (
            ["*>[N1,A]", "*>A", "1C", "=", "*>N1", "1C", "=="],
            7,
            "ending N1 must follow a section in the list",
        ),
        (
            ["*>[Sign,N1,A]", "*>Sign", "*>A", "1C", "=", "*>N1", "1D", "=="],
            7,
            "ending N1 must follow a section in the list",
        ),
        (
            ["*>[A,B,N2,N1]", "*>A", "1C", "=", "*>N1", "1C", "=", "*>N2", "1C",
             "=", "*>B", "1C", "=="],
            7,
            "ending N2 has no match after section B",
        ),
        # Tokens
        (["C7"], 7, "unknown token"),
        (["16C"], 7, "unknown token"),
        (["1..C"], 7, "unknown token"),
        (["1C(D7)E"], 7, "unknown token"),
        (["1C(x)", "=="], 7, "unknown token"),
        (["1H7"], 7, "unknown token"),
        (["1r;", "=="], 7, "unknown token"),
        (["1r(C)", "=="], 7, "unknown token"),
        (["1C7zz"], 7, "unknown chord quality"),
        (["1C(D7zz)"], 7, "unknown chord quality"),
        (["1C/C", "=="], 7, "bass equals the root"),
        (["1C7(D/D)", "=="], 7, "bass equals the root"),
        (["1C7(C7)", "=="], 7, "alternative equals the chord"),
        (["1C7/E(C7/E)", "=="], 7, "alternative equals the chord"),
        # Durations
        (["2%3C", "=="], 7, "written 1."),
        (["4%1C", "=="], 7, "written 4"),
        (["8%10C", "=="], 7, "not reduced"),
    ],
)  # fmt: skip
def test_rejects_with_line(data: list[str], line: int, reason: str) -> None:
    error = rejected(jazz(*data))

    assert error.line == line
    assert reason in error.reason


def test_blank_line_before_the_spine() -> None:
    error = rejected("\n" + jazz("1C", "=="))

    assert (error.line, "blank line" in error.reason) == (1, True)


def test_blank_line_after_the_end_before_a_reference() -> None:
    error = rejected(jazz("1C", "==") + "\n!!!EEV: invented\n")

    assert (error.line, "blank line" in error.reason) == (10, True)


def test_missing_spine() -> None:
    error = rejected(HEAD + "*M4/4\n*A-:\n1C\n==\n*-\n")

    assert (error.line, "**jazz" in error.reason) == (4, True)


def test_no_spine_at_all() -> None:
    # Only references and comments: the error points at the last line.
    error = rejected(HEAD + "!! no spine\n")

    assert (error.line, "missing **jazz" in error.reason) == (4, True)


def test_no_chord() -> None:
    # The error points at the **jazz line.
    error = rejected(HEAD + "**jazz\n*M4/4\n*A-:\n*-\n")

    assert (error.line, "no chord" in error.reason) == (4, True)


def test_missing_end() -> None:
    error = rejected(HEAD + "**jazz\n*M4/4\n*A-:\n1C\n==\n")

    assert (error.line, "*-" in error.reason) == (8, True)


def test_data_after_end() -> None:
    error = rejected(jazz("1C", "==") + "1D\n")

    assert (error.line, "after *-" in error.reason) == (10, True)


@pytest.mark.parametrize(
    ("text", "line", "reason"),
    [
        # Header problems point at the **jazz line, where the header ends.
        ("!!!COM: Nobody, A.\n**jazz\n*M4/4\n*C:\n1C\n==\n*-\n", 2, "title"),
        ("!!!OTL: Invented Tune\n**jazz\n*M4/4\n*C:\n1C\n==\n*-\n", 2, "composer"),
        (
            "!!!OTL: Tune\n!!!OTL: Tune\n!!!COM: N\n**jazz\n*M4/4\n*C:\n1C\n==\n*-\n",
            2,
            "title",
        ),
        # Meter and key must come before the first chord, which the error points at.
        ("!!!OTL: Tune\n!!!COM: N\n**jazz\n*C:\n1C\n==\n*-\n", 5, "time signature"),
        ("!!!OTL: Tune\n!!!COM: N\n**jazz\n*M4/4\n1C\n==\n*-\n", 5, "key"),
    ],
)
def test_rejects_missing_metadata(text: str, line: int, reason: str) -> None:
    error = rejected(text)

    assert error.line == line
    assert reason in error.reason


# --- strip_extras --------------------------------------------------------------


def test_strip_extras_keeps_title_composers_year() -> None:
    assert strip_extras(ANNOTATED) == STRIPPED


@pytest.mark.parametrize("text", [ANNOTATED, tune("Aaaa Bbbb", "Cccc, D.")])
def test_strip_extras_reads_back_the_same_chart(text: str) -> None:
    assert parse(strip_extras(text)) == parse(text)
