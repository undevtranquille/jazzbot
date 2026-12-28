"""charts.grid: a chord grid a user typed, read into **jazz. Invented progressions."""

import random

import pytest

from jazzbot.charts.grid import GridError, jazz_chord, read_grid
from jazzbot.charts.humdrum import QUALITIES
from jazzbot.charts.transpose import Key, parse_key
from jazzbot.harmony.adapter import TONAL_QUALITY

# Typed root -> **jazz root, 21 of them.
ROOTS = {n + a: n + h for n in "CDEFGAB" for a, h in [("", ""), ("b", "-"), ("#", "#")]}


def key(name: str) -> Key:
    k = parse_key(name)
    assert k is not None
    return k


@pytest.mark.parametrize("quality", sorted(QUALITIES))
def test_tonal_spelling_reads_back_on_every_root(quality: str) -> None:
    # tonal's names are the usual spellings, and the ones suggestions show.
    for root, jazz in ROOTS.items():
        assert jazz_chord(root + TONAL_QUALITY[quality]) == jazz + quality


# The other spellings a user may type, and their one **jazz writing (the fixed
# conventions), or None: not in the vocabulary, or read only by guessing.
@pytest.mark.parametrize(("typed", "jazz"), [
    ("CM", "C"), ("Cmaj", "C"), ("CMIN", "C:min"), ("C-", "C:min"), ("CMI7", "C:min7"),
    ("C−7", "C:min7"), ("CΔ", "C:maj7"), ("C^", "C:maj7"), ("CM7", "C:maj7"),
    ("CMA7", "C:maj7"), ("Cj7", "C:maj7"), ("C7M", "C:maj7"), ("C∆7", "C:maj7"),
    ("Cm(maj7)", "C:min:maj7"), ("C-Δ", "C:min:maj7"), ("Cm7M", "C:min:maj7"),
    ("Cø", "Ch7"), ("Ch7", "Ch7"), ("Cm7(b5)", "Ch7"), ("Cm7-5", "Ch7"), ("Cø9", "Ch9"),
    ("C°", "Co"), ("Cº7", "Co7"), ("C+", "C+"), ("C7+", "C7#5"), ("C+7", "C7#5"),
    ("CΔ+", "C:maj7#5"), ("CΔ9", "C:maj9"), ("C6/9", "C69"), ("C6(9)", "C69"),
    ("Csus", "Csus"), ("C7susb9", "C7b9sus"), ("C2", "Cadd9"), ("C(9)", "Cadd9"),
    ("Cm(add9)", "C:minadd9"), ("Calt", "C7alt"), ("C7(13)", "C13"),
    ("C7b9(13)", "C13b9"), ("C7(b9,#11)", "C7b9#11"), ("C7#5b9", "C7b9#5"),
    ("C7-9", "C7b9"), ("C7+9", "C7#9"), ("C9+4", "C9#11"),
    ("Ebm7/Db", "E-:min7/D-"), ("B♭m7/F♯", "B-:min7/F#"),
    ("C-5", None), ("c7", None), ("C5", None), ("Cmaj11", None), ("Bbb7", None),
    ("C7(Gb7)", None), ("7", None), ("C7b5#5", None), ("Csus4sus2", None),
])  # fmt: skip
def test_every_spelling_has_its_one_writing(typed: str, jazz: str | None) -> None:
    assert jazz_chord(typed) == jazz


@pytest.mark.parametrize(("text", "written"), [
    ("4/4 Dm7 G7/B | Cmaj7", "*M4/4 *C: 2D:min7 2G7/B = 1C:maj7 =="),
    ("| Dm7, G7\nC - A7 |", "*M4/4 *C: 2D:min7 2G7 = 2C 2A7 =="),
    ("3/4 C / F || G", "*M3/4 *C: 2C 4F = 2.G =="),
    ("C | % | N.C.", "*M4/4 *C: 1C = 1C = 1r =="),
    ("5/4 C | 3/4 F | F", "*M5/4 *C: 4%5C = *M3/4 2.F = 2.F =="),
    ("6/8 C D E F G A |", "*M6/8 *C: 8C 8D 8E 8F 8G 8A =="),
    # No "|": one chord per bar, whatever the lines and commas.
    ("A: Dm7, G7\nB: C %", "*>[A,B] *M4/4 *C: *>A 1D:min7 = 1G7 = *>B 1C = 1C =="),
    ("C 3/4 F", "*M4/4 *C: 1C = *M3/4 2.F =="),
    ("3/4\n[A] C | F\nA: G\nA2: C",
     "*>[A,A2,A3] *M3/4 *C: *>A 2.C = 2.F = *>A2 2.G = *>A3 2.C =="),
])  # fmt: skip
def test_grid_is_written_as_jazz(text: str, written: str) -> None:
    assert " ".join(read_grid(text, key("C")).text.split()[1:-1]) == written


def test_key_line_and_warnings() -> None:
    grid = read_grid("F#m7 C#7/C# Bm", key("F#m"))

    assert grid.text.split()[2] == "*f#:"
    assert grid.chart.tonality == "F#m"
    assert grid.warnings == ["bars_assumed", "meter_assumed", "bass_dropped"]


@pytest.mark.parametrize(("text", "reason"), [
    ("C F G | C", "bad_bar"),  # three chords do not split 4/4
    ("C / / | F", "bad_bar"),  # three beats
    ("/ C | F", "bad_bar"),
    ("C / F", "bad_bar"),  # beats without bars
    ("3/4 C | 4/4 %", "bad_bar"),  # a repeat across a meter change
    ("C 4/4 F | G", "bad_bar"),  # a meter mid-bar
    ("C | % F", "bad_bar"),  # "%" stands alone
    ("C7(b9 | F", "unknown_chord"),  # an unclosed "(" stays in its chord
    ("C | | F", "empty_bar"),
    ("C | - | F", "empty_bar"),
    ("|: C | F :|", "unsupported_syntax"),
    ("C | F x2", "unsupported_syntax"),
    ("1. C | F", "unsupported_syntax"),
    ("C | D.S.", "unsupported_syntax"),
    ("[N1] C | F", "unsupported_syntax"),  # not a section name
    ("[Intro] C\n[Intro] F", "unsupported_syntax"),  # Intro2 is none either
    ("C | F\n[A] G", "unsupported_syntax"),  # bars before the first label
    ("A: 3/4\nB: C | F", "unsupported_syntax"),  # two labels on one bar
    ("N.C. | N.C.", "empty_chart"),
])  # fmt: skip
def test_refusals(text: str, reason: str) -> None:
    with pytest.raises(GridError) as error:
        read_grid(text, key("C"))
    assert error.value.reason == reason


def test_every_unknown_chord_in_one_refusal() -> None:
    with pytest.raises(GridError) as error:
        read_grid("C | Fm7x | Do7 G | H7 | C D E | Xa | Xb | Xc", key("C"))

    assert error.value.reason == "unknown_chord"
    message = str(error.value)
    assert "bar 2 'Fm7x'" in message and "Fm7" in message
    assert "bar 3 'Do7'" in message and "C7" in message
    assert "bar 4 'H7';" in message  # no root, no suggestion
    assert "and 1 more" in message  # six unknown chords; the bad bar 5 waits
    assert "do not guess" in message


def test_random_grids_pass_the_reader() -> None:
    # read_grid re-reads what it writes: a writer bug raises here.
    rng = random.Random(7)
    chords = [r + q for r in ROOTS for q in TONAL_QUALITY.values()]
    for _ in range(200):
        n = rng.choice([2, 3, 4, 5, 6])
        sizes = rng.choices([d for d in range(1, n + 1) if n % d == 0], k=4)
        bars = [rng.choices(chords, k=k) for k in sizes]
        grid = read_grid(f"{n}/4 " + " | ".join(map(" ".join, bars)), key("Eb"))
        written = [m.chords for p in grid.chart.parts for m in p.measures]
        assert [len(c) for c in written] == sizes
