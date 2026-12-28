"""A chart the reader accepted, as tonal's input: chord symbols in played order.

tonal returns its results by position in the list it is given, so each played item keeps
its source chord and where it stands in the file: a caller maps results back by index.
"""

from dataclasses import dataclass

from jazzbot.charts.humdrum import Chart, Chord, unfold
from jazzbot.charts.transpose import Key

# Our quality -> tonal's writing, every quality listed by hand: a quality the reader
# gains has no writing until one is chosen and tested. Where tonal's dictionary differs
# from our degrees, its reading is kept as a known margin: 11 has no third, 7b13 no
# fifth, 7alt is 7#5#9.
_SAME = """
    6 69 add9 7 7susadd3 7alt 9 11 13 7b9sus
    7b5 7#5 7b9 7#9 7#11 7b13 9#5 9b5 9#11 13b9 13#11
    7#9#5 7#9b5 7b9#5 7b9b5 7b9#9 7b9#11 7#9#11 7b9b13 7#9b13 13#9 13b9#11 sus2
"""
TONAL_QUALITY: dict[str, str] = {q: q for q in _SAME.split()} | {
    "": "", "o": "dim", "+": "aug", "sus": "sus4", "h7": "m7b5", "h9": "m9b5", "o7": "dim7",
    "7sus": "7sus4", "9sus": "9sus4", "13sus": "13sus4",
    "7b13sus": "7sus4b13",  # tonal's "7b13sus" drops the fifth
    # tonal does not know ":" and reads "-" as minor: :min is m, :maj is maj.
    ":min": "m", ":min6": "m6", ":min69": "m69", ":minb6": "mb6", ":min7": "m7",
    ":min9": "m9", ":min11": "m11", ":min13": "m13", ":min:maj7": "mMaj7",
    ":min:maj9": "mMaj9", ":minadd9": "madd9", ":maj13": "maj13",
    ":maj7": "maj7", ":maj9": "maj9", ":maj7#5": "maj7#5", ":maj7#11": "maj7#11",
    ":maj9#11": "maj9#11", ":maj7#9#11": "maj7#9#11",
}  # fmt: skip


def symbol(chord: Chord) -> str:
    """tonal's writing of `chord`, without its alternative or fermata."""
    if chord.root is None or chord.quality is None:
        return "N.C."  # a rest: tonal's no-chord, which no key claims
    # The reader has already spelled the flats "b": B- is Bb.
    bass = f"/{chord.bass}" if chord.bass else ""
    return chord.root + TONAL_QUALITY[chord.quality] + bass


@dataclass(frozen=True, slots=True)
class Played:
    """One chord as played, and where it stands in the file."""

    chord: Chord  # the source: its text, beat, alternative and fermata
    section: str | None  # the part's label; None in a chart without labels
    measure: int  # the bar's number in the file
    bar: int  # 1-based, in played order: tonal reads a new bar where this changes

    @property
    def value(self) -> str:
        return symbol(self.chord)

    def as_tonal(self) -> dict[str, object]:
        # [n, d] quarter notes: an exact fraction (6%1 has no finite decimal).
        duration = list(self.chord.duration.as_integer_ratio())
        return {"value": self.value, "duration": duration, "bar": self.bar}


def played(chart: Chart) -> list[Played]:
    """Every chord and rest of `chart`, in played order."""
    measures = [(part.label, m) for part in unfold(chart) for m in part.measures]
    return [
        Played(chord, label, measure.number, bar)
        for bar, (label, measure) in enumerate(measures, start=1)
        for chord in measure.chords
    ]


def played_size(chart: Chart) -> int:
    """len(played(chart)), counted without building it: a short section list can
    repeat a part thousands of times, and building every played chord would block
    the event loop before any cap applies."""
    size = {id(part): sum(len(m.chords) for m in part.measures) for part in chart.parts}
    return sum(size[id(part)] for part in unfold(chart))


def tonal_key(key: Key) -> str:
    """tonal's name of `key`: "Eb major", "F# minor"."""
    return f"{key.tonic} {'minor' if key.minor else 'major'}"
