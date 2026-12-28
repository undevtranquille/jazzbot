"""Read a chord grid a user typed into a **jazz chart the strict reader accepts.

The model passes the user's text as typed and this module spells every chord: the LLM
never writes humdrum. The reader stays the judge: read_grid parses what it writes, and
a refusal there is a bug, never the user's.

Grid (chord notation only: form, repeats and endings come later)
- Bars: "|" or "||" is a bar line, and a new line ends a bar. A grid without any "|"
  holds one chord per bar (warning bars_assumed) and refuses "/": beats need bars.
- Chords are separated by spaces, commas or a lone "-". A lone "/" adds a beat to the
  chord before it; "%" alone repeats the previous bar; N.C. is a rest.
- A meter n/d may open the grid or a bar (default 4/4, warning meter_assumed). Without
  "/", a bar's chords split it evenly; with "/", each chord and slash is one beat.
- "A:" or "[A]" at a line start opens a section; a repeated label is numbered (A2...).
- Refused: repeat signs, endings and form markers, an empty bar, a rest-only grid.

Chords
A symbol is read as degrees, then looked up in QUALITIES: every spelling of a chord
lands on its one writing, without a table of aliases. Fixed conventions: "-" right
after the root is minor, elsewhere a flat; 7+ is 7#5; Δ or ^ alone is a major seventh,
M, maj or ma alone the triad; ° alone the triad; 2 is add9; a natural 11 or 13 over a
seventh implies the ninth; a bass equal to the root is dropped (warning bass_dropped).
A chord outside the vocabulary is never guessed: every one is listed in a single
refusal, with suggestions in tonal's usual spelling.
"""

import re
from dataclasses import dataclass
from difflib import get_close_matches
from fractions import Fraction

from jazzbot.charts.humdrum import (
    QUALITIES,
    SECTION_RE,
    SIMPLE_DURATIONS,
    Chart,
    parse,
)
from jazzbot.charts.transpose import Key, key_line
from jazzbot.harmony.adapter import TONAL_QUALITY

# Lookalikes from phones and word processors, folded before anything is read.
_FOLD = str.maketrans("∆º˚Ø⌀−–—♭♯｜‖", "Δ°°øø---b#||")
_SYMBOL_RE = re.compile(r"([A-G][b#]?)(.*?)(?:/([A-G][b#]?))?")
_PARENS_RE = re.compile(r"\(([^()]*)\)")
# Minor only right after the root; "m" before "a" is major (ma, maj), except madd.
_MINOR_RE = re.compile(r"[mM][iI][nN]?|m(?![aA](?!dd))|-")
_PIECE_RE = re.compile(
    r"(?P<major>[mM][aA][jJ]?|M|Δ|\^|j)|(?P<half>ø|h)|(?P<dim>dim|°|o)"
    r"|(?P<aug>aug|\+(?![4569]|1[13]))|(?P<alter>[-b#+](?:5|6|9|11|13|4))"
    r"|(?P<ext>13|11|9|7|69|6|2)|(?P<alt>alt)|(?P<sus>sus[24]?)|(?P<add>add(?:2|3|9|11|13))"
)
_BY_DEGREES = {frozenset(degrees): writing for writing, degrees in QUALITIES.items()}
_SOLFEGE = {"Do": "C", "Ré": "D", "Re": "D", "Mi": "E", "Fa": "F", "Sol": "G", "La": "A", "Si": "B"}  # fmt: skip

# Commas split chords outside (...); an unclosed "(" stays in its token.
_TOKEN_RE = re.compile(r"(?:[^\s,(]|\([^)]*\)?)+")
_LABEL_RE = re.compile(r"\s*(?:\[([^\]]*)\]|([A-Z][A-Za-z0-9]*):)")
_METER_RE = re.compile(r"[1-9][0-9]*/[1-9][0-9]*")
_REST_RE = re.compile(r"n\.?c\.?", re.IGNORECASE)
_FORM_RE = re.compile(
    r":.*|.*:|x\d+|\d+x|\(x?\d+x?\)|\d+\.|d\.[cs]\..*|\./\.|-/-|coda|segno|fine",
    re.IGNORECASE,
)


class GridError(ValueError):
    """A grid refused, with a stable reason and a message the model acts on."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class Grid:
    text: str  # the **jazz chart, accepted by the reader
    chart: Chart
    warnings: list[str]  # to tell the user: meter_assumed, bars_assumed, bass_dropped


def _degrees(quality: str) -> frozenset[str]:
    """The degrees `quality` spells; empty, so in no writing, if a piece is unread."""
    minor = _MINOR_RE.match(quality)
    pos = minor.end() if minor else 0
    third, fifth, seventh, major, dim = "b3" if minor else "3", "5", False, False, False
    extra: set[str] = set()
    while pos < len(quality):
        if (piece := _PIECE_RE.match(quality, pos)) is None:
            return frozenset()
        pos, kind, text = piece.end(), piece.lastgroup, piece[0]
        # A third or fifth changed twice (C7b5#5, Csus4sus2) is unknown, never respelled.
        new_fifth = kind in ("half", "dim", "aug", "alt") or text[1:] == "5"
        new_third = kind in ("half", "dim", "sus")
        if (new_fifth and fifth != "5") or (new_third and third != "3"):
            return frozenset()
        if kind == "major":
            major, seventh = True, seventh or text in ("Δ", "^")
        elif kind in ("half", "dim"):  # ø is a seventh chord, ° the triad
            third, fifth, dim = "b3", "b5", kind == "dim"
            seventh = seventh or kind == "half"
        elif kind == "aug":
            fifth = "#5"
        elif kind == "alter":
            degree = text.replace("+", "#").replace("-", "b").replace("4", "11")
            if degree[1:] == "5":
                fifth = degree
            else:
                extra.add(degree)
        elif kind == "ext":
            extra |= {"2": {"9"}, "69": {"6", "9"}, "7": set()}.get(text, {text})
            seventh = seventh or text in ("7", "9", "11", "13")
        elif kind == "alt":
            seventh, fifth = True, ""
            extra.add("alt")
        elif kind == "sus":
            third = "2" if text == "sus2" else "4"
        else:  # add
            extra.add("9" if text == "add2" else text[3:])
    if seventh and extra & {"11", "13"} and not extra & {"9", "b9", "#9"}:
        extra.add("9")
    if seventh:
        extra.add("7" if major else "bb7" if dim else "b7")
    return frozenset({"1", third, fifth} | extra) - {""}


def _chord(symbol: str) -> tuple[str, bool] | None:
    """The **jazz chord of `symbol`, and whether a bass equal to the root was dropped."""
    symbol = symbol.translate(_FOLD).replace("6/9", "69")
    match = _SYMBOL_RE.fullmatch(symbol)
    if match is None or symbol.startswith("Do"):  # Do7 is solfège, never D°7
        return None
    root, quality, bass = match.groups()
    # Natural tensions in parentheses are added, never a seventh: C6(9) is C69.
    quality = _PARENS_RE.sub(
        lambda m: "".join(
            "add" + t if t.isdigit() else t for t in re.split(r"[,\s]+", m[1])
        ),
        quality,
    )
    writing = _BY_DEGREES.get(_degrees(quality))
    if writing is None:
        return None
    tail = f"/{bass}" if bass and bass != root else ""
    # Humdrum writes a flat "-", in the notes only: the writing's "b" are degrees.
    return root.replace("b", "-") + writing + tail.replace("b", "-"), bass == root


def jazz_chord(symbol: str) -> str | None:
    """The one **jazz writing of a typed chord symbol, or None for an unknown chord."""
    chord = _chord(symbol)
    return chord[0] if chord else None


def _suggest(token: str) -> list[str]:
    for name, letter in _SOLFEGE.items():
        fixed = token.replace(name, letter, 1)
        if token.startswith(name) and jazz_chord(fixed):
            return [fixed]
    root = re.match(r"[A-Ga-g][b#]?", token)
    names = [root[0].capitalize() + q for q in TONAL_QUALITY.values()] if root else []
    return get_close_matches(token, names, n=3)


def _bars(text: str, warnings: list[str]) -> list[tuple[str | None, list[str]]]:
    """Each bar's section label (numbered when repeated) and tokens."""
    barred = "|" in text
    raw: list[tuple[str | None, list[str]]] = []
    for line in filter(str.strip, text.split("\n")):
        label, line = None, line.lstrip().lstrip("|")
        if match := _LABEL_RE.match(line):
            label = match[1] if match[1] is not None else match[2]
            line = line[match.end() :]
        # A lone "-" only separates chords.
        cells = [
            [t for t in _TOKEN_RE.findall(cell) if t != "-"]
            for cell in line.strip().strip("|").split("|")
        ]
        if not barred:  # no bar lines: one chord per bar
            if "/" in cells[0]:
                raise GridError("bad_bar", "mark the bars with '|' to count beats")
            cells = [[t] for t in cells[0]]
        raw += [(label if i == 0 else None, cell) for i, cell in enumerate(cells)]
    # A meter alone (on its line, or before a chord in a grid without bars) opens the
    # bar after it.
    for i in range(len(raw) - 2, -1, -1):
        label, cell = raw[i]
        if cell and all(_METER_RE.fullmatch(t) for t in cell):
            after = raw.pop(i + 1)
            if label and after[0]:
                raise GridError(
                    "unsupported_syntax", f"two labels on one bar: {label}, {after[0]}"
                )
            raw[i] = (label or after[0], cell + after[1])
    if not barred and len(raw) > 1:
        warnings.append("bars_assumed")
    seen: list[str] = []
    for i, (label, cell) in enumerate(raw):
        if label is not None:
            base, n = label.rstrip("0123456789"), 2
            while label in seen:  # A, A, B, A: A, A2, B, A3
                label, n = f"{base}{n}", n + 1
            if not SECTION_RE.fullmatch(label):
                typed = raw[i][0]
                why = "appears twice" if label != typed else "is not a section name"
                raise GridError(
                    "unsupported_syntax", f"label {typed!r} {why} (A, B, Intro)"
                )
            seen.append(label)
            raw[i] = (label, cell)
    if seen and raw[0][0] is None:
        raise GridError("unsupported_syntax", "label the first bars too (A:)")
    return raw


def _duration(beats: int, unit: int) -> str:
    value = Fraction(beats, unit)  # in whole notes
    return SIMPLE_DURATIONS.get(value) or f"{value.denominator}%{value.numerator}"


def read_grid(text: str, key: Key) -> Grid:
    """The grid `text`, in `key`, as a **jazz chart; GridError if refused."""
    warnings: list[str] = []
    raw = _bars(text.translate(_FOLD).replace("||", "|"), warnings)
    lines: list[str] = []  # the chart's body, from its first meter on
    unknown: list[str] = []
    bad_bar = ""  # the first bar whose beats do not fill its meter
    meter = written = ""  # this bar's meter, and the last one written
    items: list[tuple[str, int]] = []  # each (chord, beats) of the bar
    for number, (label, tokens) in enumerate(raw, start=1):
        at = f"bar {number}"
        if tokens and _METER_RE.fullmatch(tokens[0]):
            meter, tokens = tokens[0], tokens[1:]
        elif not meter:
            meter = "4/4"
            warnings.append("meter_assumed")
        beats, unit = map(int, meter.split("/"))
        if not tokens:
            raise GridError("empty_bar", f"{at} is empty: ask the user")
        if tokens == ["%"]:  # items stay the previous bar's
            if meter != written:
                raise GridError("bad_bar", f"{at}: '%' repeats no bar in {meter}")
        else:
            items = []
            for token in tokens:
                if token == "/":
                    if not items:
                        raise GridError("bad_bar", f"{at} starts with '/'")
                    items[-1] = (items[-1][0], items[-1][1] + 1)
                elif _METER_RE.fullmatch(token):
                    raise GridError("bad_bar", f"{at} {token!r}: a meter opens a bar")
                elif token == "%":
                    raise GridError("bad_bar", f"{at}: '%' stands alone in its bar")
                elif _FORM_RE.fullmatch(token):
                    raise GridError(
                        "unsupported_syntax",
                        f"{at} {token!r}: write the repeated bars out, no signs",
                    )
                elif _REST_RE.fullmatch(token):
                    items.append(("r", 1))
                elif chord := _chord(token):
                    items.append((chord[0], 1))
                    if chord[1] and "bass_dropped" not in warnings:
                        warnings.append("bass_dropped")
                else:
                    maybe = ", ".join(_suggest(token))
                    unknown.append(
                        f"{at} {token!r} (maybe {maybe})"
                        if maybe
                        else f"{at} {token!r}"
                    )
                    items.append(("?", 1))
            if "/" in tokens:
                if sum(b for _, b in items) != beats:
                    bad_bar = bad_bar or f"{at} does not fill {meter}"
            elif beats % len(items):
                bad_bar = bad_bar or f"{at}: {len(items)} chords in {meter}"
            else:
                items = [(c, beats // len(items)) for c, _ in items]
        if meter != written:
            lines.append(f"*M{meter}")
            written = meter
        if label:
            lines.append(f"*>{label}")
        lines += [_duration(b, unit) + c for c, b in items] + ["="]
    # Unknown chords first: the user is asked about every chord at once.
    if unknown:
        more = f"; and {len(unknown) - 5} more" if len(unknown) > 5 else ""
        raise GridError(
            "unknown_chord",
            f"unknown chords: {'; '.join(unknown[:5])}{more}:"
            " ask the user what they meant; do not guess a chord",
        )
    if bad_bar:
        raise GridError("bad_bar", f"{bad_bar}: ask the user, or mark beats with ' / '")
    if all(not line[0].isdigit() or line.endswith("r") for line in lines):  # rests only
        raise GridError("empty_chart", "the grid holds no chord")
    labels = [label for label, _ in raw if label]
    sections = [f"*>[{','.join(labels)}]"] if labels else []
    # The key follows the first meter; the last bar line closes the chart.
    head = ["**jazz", *sections, lines[0], key_line(key)]
    text = "\n".join([*head, *lines[1:-1], "==", "*-"]) + "\n"
    return Grid(text, parse(text, metadata=False), warnings)
