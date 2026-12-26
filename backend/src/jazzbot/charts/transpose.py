"""Transpose a **jazz chart: move every note by the interval between two keys.

The input is a text the strict reader (charts.humdrum) has accepted. Only the key line
and the notes of chord lines are rewritten; every other line is copied, so the form
cannot change. The quality is copied as written, and the mode is kept.
"""

import re
from dataclasses import dataclass

from jazzbot.charts.humdrum import Chart

_LETTERS = "CDEFGAB"
_NATURAL = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# Semitones above the tonic -> letters above the tonic's letter. Each note is spelled
# as a degree of the target key: F# and Bb in C, G# (the leading tone) in A minor.
_DEGREE = (0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6)
_ACCIDENTAL = {-1: "-", 0: "", 1: "#"}  # Humdrum writes a flat "-"

# The contract's key format ("Ab", "F#m"), letter in either case: "BB" is refused.
_KEY_RE = re.compile(r"([A-Ga-g])([b#]?)(m?)")
_KEY_LINE_RE = re.compile(r"\*[A-Ga-g][-#]?:")
# Qualities hold no uppercase letter: in a chord line, each match is a root, a bass,
# or the alternative's root or bass. Comments and references start with "!".
_NOTE_RE = re.compile(r"[A-G][-#]?")
_NOT_A_CHORD = ("!", "*", "=")


@dataclass(frozen=True)
class Key:
    tonic: str  # contract spelling: "Eb", "F#"
    minor: bool

    @property
    def pitch(self) -> int:
        return _pitch(self.tonic.replace("b", "-"))

    @property
    def name(self) -> str:
        """As the contract's tonality: "Eb", "F#m"."""
        return self.tonic + ("m" if self.minor else "")

    def same(self, other: Key) -> bool:
        """The same key whatever the spelling: F# is Gb."""
        return (self.pitch, self.minor) == (other.pitch, other.minor)


def parse_key(text: str) -> Key | None:
    match = _KEY_RE.fullmatch(text.strip())
    if match is None:
        return None
    letter, accidental, minor = match.groups()
    return Key(letter.upper() + accidental, bool(minor))


def chart_key(chart: Chart) -> Key:
    """The key of a chart the reader accepted."""
    key = parse_key(chart.tonality)
    if key is None:
        # The reader writes the contract's format: a bug, not a refusal. An explicit
        # raise, not an assert: python -O would strip an assert.
        raise ValueError("chart tonality not in the contract's format")
    return key


def _pitch(note: str) -> int:
    """A Humdrum note ("B-", "F#") as a pitch class."""
    return (_NATURAL[note[0]] + {"": 0, "-": -1, "#": 1}[note[1:]]) % 12


def _spell(pitch: int, key: Key) -> str:
    """`pitch` as a degree of `key`, in Humdrum spelling."""
    index = _LETTERS.index(key.tonic[0]) + _DEGREE[(pitch - key.pitch) % 12]
    letter = _LETTERS[index % 7]
    shift = (pitch - _NATURAL[letter] + 6) % 12 - 6
    if abs(shift) == 2:
        # A note carries one accidental: Ebb (in Db) is written D, F## (in C#) G.
        letter = _LETTERS[(index + shift // 2) % 7]
        shift = (pitch - _NATURAL[letter] + 6) % 12 - 6
    return letter + _ACCIDENTAL[shift]


def key_line(key: Key) -> str:
    """The Humdrum line of `key`: "*E-:" for Eb, "*f#:" for F#m."""
    tonic = key.tonic.replace("b", "-")
    return f"*{tonic.lower() if key.minor else tonic}:"


def transpose(text: str, source: Key, target: Key) -> str:
    """`text` (accepted by the reader, in `source`) written in `target`."""
    shift = target.pitch - source.pitch

    def move(note: re.Match[str]) -> str:
        return _spell(_pitch(note[0]) + shift, target)

    lines = []
    for line in text.split("\n"):
        if _KEY_LINE_RE.fullmatch(line):
            line = key_line(target)
        elif line and not line.startswith(_NOT_A_CHORD):
            line = _NOTE_RE.sub(move, line)
        lines.append(line)
    return "\n".join(lines)
