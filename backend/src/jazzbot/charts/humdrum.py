"""Strict reader for Humdrum **jazz lead sheets: one spine of chord symbols.

This docstring is the notation's specification. The reader validates it and nothing
else: no alias table, no rewriting. A file that breaks a rule raises an error with its
line; a chart is either read whole or refused.

Conventions

- The file holds meaning and form (sections, parts, endings, markers, meter), not layout.
- Each meaning has exactly one writing: two spellings of the same chord are not both
  accepted.
- Free: the order of references and of preamble lines, final blank lines, references
  after the spine.
- The preamble is the spine lines before the first chord. A bar start is the
  interpretation lines between a barline and the next chord, in any order.
- A note (root, bass, key) is a letter A-G with an optional "-" (flat) or "#" (sharp).
  "-" is always a flat and never means minor: B-7 is B flat seven. The spelling is kept:
  G- is never respelled F#.

Lines

- File: UTF-8, LF line ends, final blank lines. Refused: a blank line anywhere else.
- Reference "!!!KEY: value", outside the spine, any key: exactly one OTL (title), at
  least one COM or COM1, COM2... (composers), at most one ODT (year, four digits,
  1800-2100); parse(text, metadata=False) waives OTL and COM, for a chart that is not
  stored. Refused: no colon, not exactly one space after it, a tab, blanks around the
  value, a reference inside the spine.
- Comment "!!text", anywhere. Refused: a local comment "!text".
- Spine: "**jazz" alone, one column, closed by "*-"; after "*-", only references and
  comments. Refused: a tab, a second spine, data after "*-".
- Time signature "*Mn/d": one in the preamble, a change at a bar start. Refused: none
  before the first chord, a change mid-bar, two at the same place, a change to the meter
  in force.
- Key "*X:" major, "*x:" minor ("*A-:" A flat major, "*f#:" F sharp minor): exactly one,
  in the preamble. Refused: a second key.
- Barline "=" or "==", alone on its line. Refused: a barline before the first chord, two
  with no chord between them, a chord after the last one, a last barline that is not
  "==" right before "*-".
- Section label "*>L", in the preamble or at a bar start. Refused: mid-bar, a bad form,
  a repeated label (endings excepted), an empty section (see Sections).
- Section list "*>[L,L,...]": at most one, in the preamble, required once any label
  exists; it names only labels of the chart, and every label. Refused: a list after the
  first chord, a missing or unknown label, an ending that does not resolve.
- Chord "DUR ROOT QUALITY [/BASS] [(ALT)] [;]": a root alone is a major triad; (ALT) is
  an alternative chord (root, quality, optional bass, no duration); a final ";" is a
  fermata. Refused: an unknown quality, a bass equal to the root, an alternative equal
  to the chord.
- Rest "DURr". Refused: a fermata or an alternative on a rest.
- Duration: 1 2 4 8 (whole to eighth) with one optional dot, or n%m, m/n of a whole note
  (4%5 is five quarters). Refused: a fraction that is not reduced (8%10), or that has a
  simple writing (2%3 is written 1.).
- Bar: the durations of each bar add up exactly to the meter in force. Refused: any
  other sum.

Sections

- A section is one capital letter other than N, optionally followed by digits (A, B2).
  An ending is N and a number (N1, N2). The named labels are Intro, Verse, Coda, Outro,
  and the markers ToCod and Sign.
- Labels are unique within a file, except endings: a head and a solo section can each
  have their own N1 and N2.
- A section holds at least one bar, with two exceptions: a marker may be empty, and so
  may an ending that a section label follows immediately (that section is the ending).
- Once a chart has a label, every chord belongs to a section.
- An ending in the list belongs to the nearest section before it in the list, markers
  skipped; in the body, it is the first ending of that name after that section. With a
  body A ... N1 ... N2 ... S ... N1 ... N2 ... and the list *>[A,N1,A,N2,S,N1,S,N2], the
  second N1 in the list is the N1 that follows S.

Chord qualities

QUALITIES below is the closed list: each writing with its degrees. Every writing follows
these rules:

- ":" comes right before each maj or min, and nowhere else.
- maj is always followed by an extension, because it implies a major seventh: the major
  triad is the root alone.
- The order is base, then extension, then alterations, then suffixes (sus, then add).
- Alterations come in the order 9, 5, 6, 11, 13, with b before # on the same degree. b5
  and #5 replace the fifth; b9, #9, #11 and b13 are added.
- An alteration never starts a quality.
- Any other writing is an unknown quality: ":" missing or misplaced, maj without an
  extension, an alteration first, alterations out of order, a writing QUALITIES does not
  list.
"""

import re
from fractions import Fraction
from math import gcd

from pydantic import BaseModel


class HumdrumError(ValueError):
    """A file the reader refuses: the 1-based line and why."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line
        self.reason = reason


class Chord(BaseModel):
    """One token: a chord, or a rest when `root` is None."""

    beat: Fraction  # offset from the start of the bar, in quarter notes
    duration: Fraction  # in quarter notes
    text: str  # the token as written
    root: str | None  # "Bb"
    quality: str | None  # a key of QUALITIES ("" for a major triad)
    bass: str | None = None
    alternative: Chord | None = None  # the chord in parentheses
    fermata: bool = False


class Measure(BaseModel):
    number: int  # 1-based, in file order
    time_signature: str  # the meter in force: it can change at a bar start
    chords: list[Chord]
    double_bar: bool


class Part(BaseModel):
    label: str | None  # None: a chart without labels, one unlabeled part
    measures: list[Measure]  # empty for a marker, or an ending that names a section


class Chart(BaseModel):
    title: str  # as written
    composers: list[str]  # in file order
    year: int | None
    tonality: str  # "Ab", "F#m"
    time_signature: str  # the first meter: "4/4"
    parts: list[Part]  # in file order; only endings repeat
    part_order: list[str]  # the *>[...] list; [] for a chart without labels


# Each writing and its degrees; no two writings share their degrees.
QUALITIES: dict[str, tuple[str, ...]] = {
    writing: tuple(degrees.split())
    for writing, degrees in {
        "": "1 3 5",
        ":min": "1 b3 5",
        "o": "1 b3 b5",  # diminished triad
        "+": "1 3 #5",  # augmented triad
        "sus": "1 4 5",
        "sus2": "1 2 5",  # suspended second
        "6": "1 3 5 6",
        ":min6": "1 b3 5 6",
        "69": "1 3 5 6 9",
        ":min69": "1 b3 5 6 9",
        "add9": "1 3 5 9",
        ":minadd9": "1 b3 5 9",
        ":minb6": "1 b3 5 b6",  # minor triad, added flat sixth
        "7": "1 3 5 b7",
        ":maj7": "1 3 5 7",
        ":min7": "1 b3 5 b7",
        ":min:maj7": "1 b3 5 7",
        "h7": "1 b3 b5 b7",  # half-diminished seventh
        "h9": "1 b3 b5 b7 9",
        "o7": "1 b3 b5 bb7",  # diminished seventh
        "7sus": "1 4 5 b7",
        "7susadd3": "1 3 4 5 b7",  # suspended fourth, third added
        "7alt": "1 3 b7 alt",  # alterations left unspecified: a tag, not degrees
        "9": "1 3 5 b7 9",
        ":maj9": "1 3 5 7 9",
        ":min9": "1 b3 5 b7 9",
        ":min:maj9": "1 b3 5 7 9",
        "9sus": "1 4 5 b7 9",
        "11": "1 3 5 b7 9 11",
        ":min11": "1 b3 5 b7 9 11",
        "13": "1 3 5 b7 9 13",  # eleventh omitted
        ":maj13": "1 3 5 7 9 13",
        ":min13": "1 b3 5 b7 9 13",
        "13sus": "1 4 5 b7 9 13",
        "7b5": "1 3 b5 b7",
        "7#5": "1 3 #5 b7",
        "7b9": "1 3 5 b7 b9",
        "7#9": "1 3 5 b7 #9",
        "7#11": "1 3 5 b7 #11",
        "7b13": "1 3 5 b7 b13",
        "7#9#5": "1 3 #5 b7 #9",
        "7#9b5": "1 3 b5 b7 #9",
        "7b9#5": "1 3 #5 b7 b9",
        "7b9b5": "1 3 b5 b7 b9",
        "7b9#9": "1 3 5 b7 b9 #9",
        "7b9#11": "1 3 5 b7 b9 #11",
        "7#9#11": "1 3 5 b7 #9 #11",
        "7b9b13": "1 3 5 b7 b9 b13",
        "7#9b13": "1 3 5 b7 #9 b13",
        "9#5": "1 3 #5 b7 9",
        "9b5": "1 3 b5 b7 9",
        "9#11": "1 3 5 b7 9 #11",
        "13b9": "1 3 5 b7 b9 13",
        "13#9": "1 3 5 b7 #9 13",
        "13#11": "1 3 5 b7 9 #11 13",
        "13b9#11": "1 3 5 b7 b9 #11 13",
        "7b9sus": "1 4 5 b7 b9",
        "7b13sus": "1 4 5 b7 b13",
        ":maj7#5": "1 3 #5 7",
        ":maj7#11": "1 3 5 7 #11",
        ":maj9#11": "1 3 5 7 9 #11",
        ":maj7#9#11": "1 3 5 7 #9 #11",
    }.items()
}

_NOTE = r"[A-G][-#]?"
_CHORD = rf"(?P<root>{_NOTE})(?P<quality>[^/();]*)(?:/(?P<bass>{_NOTE}))?"
_CHORD_RE = re.compile(_CHORD)
# A duration, then a rest alone, or a chord with an optional alternative in parentheses
# and an optional fermata.
_TOKEN_RE = re.compile(
    r"(?P<dur>[1248]\.?|[1-9][0-9]*%[1-9][0-9]*)"
    rf"(?:(?P<rest>r)|{_CHORD}(?:\((?P<alt>[^()]*)\))?(?P<fermata>;)?)"
)
# The simple durations, in whole notes, and how each is written: a rational n%m with one
# of these values has two writings, so it is refused.
SIMPLE_DURATIONS = {
    Fraction(1, int(n)) * (Fraction(3, 2) if dot else 1): n + dot
    for n in "1248"
    for dot in ("", ".")
}

SECTION_RE = re.compile(r"[A-MO-Z][0-9]*|Intro|Verse|Coda|Outro")
_ENDING_RE = re.compile(r"N[1-9][0-9]*")
_MARKERS = ("ToCod", "Sign")
# _is_label then checks each item of the list: a single grammar for labels.
_LIST_RE = re.compile(r"\*>\[([^\]]*)\]")
_METER_RE = re.compile(r"\*M([1-9][0-9]*)/([1-9][0-9]*)")
_KEY_RE = re.compile(r"\*([A-Ga-g])([-#]?):")
# "!!!KEY: value": one space after the colon, no tab, no blank around the value.
_REFERENCE_RE = re.compile(r"!!!([^\s:]+): (\S(?:[^\t]*\S)?)")
_COMPOSER_KEY_RE = re.compile(r"COM[0-9]*")
# The references parse reads: title, composers, year.
_KEPT_REFERENCE_RE = re.compile(r"!!!(?:OTL|COM[0-9]*|ODT):")


def _spell(note: str) -> str:
    # Humdrum writes a flat as "-": B- is Bb. No enharmonic respelling.
    return note.replace("-", "b")


def _is_label(text: str) -> bool:
    """A section, an ending or a marker."""
    return bool(
        SECTION_RE.fullmatch(text) or _ENDING_RE.fullmatch(text) or text in _MARKERS
    )


def _duration(number: int, text: str) -> Fraction:
    """The duration `text` in whole notes: 1 2 4 8 with one optional dot, or n%m."""
    if "%" not in text:
        value = Fraction(1, int(text.rstrip(".")))
        return value * Fraction(3, 2) if text.endswith(".") else value
    n, m = map(int, text.split("%"))
    if gcd(n, m) != 1:
        raise HumdrumError(number, f"duration {text} is not reduced")
    value = Fraction(m, n)  # Humdrum: n%m is m/n of a whole note
    if value in SIMPLE_DURATIONS:
        raise HumdrumError(
            number, f"duration {text} is written {SIMPLE_DURATIONS[value]}"
        )
    return value


class _Reader:
    """State of one pass over the file, line by line."""

    def __init__(self) -> None:
        self.references: dict[str, list[tuple[int, str]]] = {}
        self.composers: list[tuple[int, str]] = []  # COM and COM<n>, in file order
        self.spine_line: int | None = None
        self.end_line: int | None = None
        self.previous = ""  # the last spine line, comments aside
        self.meter: str | None = None  # the meter in force
        self.first_meter: str | None = None
        self.tonality: str | None = None
        self.section_list: tuple[int, list[str]] | None = None
        self.labels: list[tuple[int, str]] = []  # in body order
        self.parts: list[Part] = []
        # The preamble, or the lines after a barline before the next chord: where a
        # label or a meter change may stand.
        self.bar_start = True
        self.meter_here = False  # a meter line already stands at this bar start
        self.first_chord_line: int | None = None
        self.chords: list[Chord] = []  # the open bar
        self.open_line = 0  # the open bar's first chord
        self.last_bar_line: int | None = None
        self.measure_meter = ""
        self.beat = Fraction(0)
        self.measures = 0

    def read(self, number: int, line: str) -> None:
        if not line:
            raise HumdrumError(number, "blank line")
        if line.startswith("!!!"):
            if self.spine_line is not None and self.end_line is None:
                raise HumdrumError(number, "reference inside the spine")
            self.reference(number, line)
            return
        if line.startswith("!!"):
            return  # a global comment
        if line.startswith("!"):
            raise HumdrumError(number, "local comment: use a global comment (!!)")
        if self.end_line is not None:
            raise HumdrumError(number, "data after *-")
        if "\t" in line:
            raise HumdrumError(number, "tab: only one spine is supported")
        if self.spine_line is None:
            if line != "**jazz":
                raise HumdrumError(number, "expected **jazz before any data")
            self.spine_line = number
        elif line.startswith("**"):
            raise HumdrumError(number, "a second spine: only one is supported")
        elif line.startswith("*"):
            self.interpretation(number, line)
        elif line.startswith("="):
            self.barline(number, line)
        else:
            self.token(number, line)
        self.previous = line

    def reference(self, number: int, line: str) -> None:
        match = _REFERENCE_RE.fullmatch(line)
        if match is None:
            raise HumdrumError(number, "bad reference record: expected !!!KEY: value")
        key, value = match.groups()
        self.references.setdefault(key, []).append((number, value))
        # Humdrum numbers several composers COM1, COM2...; plain COM may repeat too.
        if _COMPOSER_KEY_RE.fullmatch(key):
            self.composers.append((number, value))

    def interpretation(self, number: int, line: str) -> None:
        if line == "*-":
            self.end(number)
        elif line.startswith("*M"):
            self.time_signature(number, line)
        elif key := _KEY_RE.fullmatch(line):
            if self.tonality is not None:
                raise HumdrumError(number, "a second key: the key never changes")
            letter, accidental = key.groups()
            # Upper case: major; lower case: minor.
            self.tonality = _spell(letter.upper() + accidental)
            if letter.islower():
                self.tonality += "m"
        elif line.startswith("*>["):
            match = _LIST_RE.fullmatch(line)
            items = match[1].split(",") if match else []
            if not items or not all(map(_is_label, items)):
                raise HumdrumError(number, "bad section list")
            if self.section_list is not None:
                raise HumdrumError(number, "a second section list")
            if self.first_chord_line is not None:
                raise HumdrumError(number, "section list after the first chord")
            self.section_list = (number, items)
        elif line.startswith("*>"):
            self.section_label(number, line)
        else:
            raise HumdrumError(number, f"unknown interpretation {line!r}")

    def time_signature(self, number: int, line: str) -> None:
        meter = _METER_RE.fullmatch(line)
        if meter is None:
            raise HumdrumError(number, f"bad time signature {line!r}")
        if not self.bar_start:
            raise HumdrumError(number, "time signature change only at a bar start")
        if self.meter_here:
            raise HumdrumError(number, "a second time signature at the same place")
        value = f"{meter[1]}/{meter[2]}"
        if value == self.meter:
            raise HumdrumError(number, f"unchanged time signature {value}")
        self.meter = value
        self.first_meter = self.first_meter or value
        self.meter_here = True

    def section_label(self, number: int, line: str) -> None:
        label = line[2:]
        if not _is_label(label):
            raise HumdrumError(number, f"bad section label {line!r}")
        if not self.bar_start:
            raise HumdrumError(number, f"label only at a bar start: {label}")
        seen = [name for _, name in self.labels]
        if not _ENDING_RE.fullmatch(label) and label in seen:
            raise HumdrumError(number, f"label {label} repeated")
        if self.measures and not self.parts[-1].label:
            # Chords before the first label: no section holds them.
            raise HumdrumError(
                self.first_chord_line or number, "chord outside a section"
            )
        if self.labels and not self.parts[-1].measures:
            previous_line, previous = self.labels[-1]
            # An empty ending right before a section names that section as the ending.
            empty_ok = previous in _MARKERS or (
                _ENDING_RE.fullmatch(previous) and SECTION_RE.fullmatch(label)
            )
            if not empty_ok:
                raise HumdrumError(previous_line, f"section {previous} is empty")
        self.labels.append((number, label))
        self.parts.append(Part(label=label, measures=[]))

    def barline(self, number: int, line: str) -> None:
        if line not in ("=", "=="):
            raise HumdrumError(number, f"bad barline {line!r}")
        if self.first_chord_line is None:
            raise HumdrumError(number, "barline before the first chord")
        if not self.chords:
            raise HumdrumError(number, "two barlines with no chord between them")
        # Exact arithmetic: the bar's durations (beat is their running sum, in quarter
        # notes) add up to the meter in force.
        total = self.beat / 4
        numerator, denominator = map(int, self.measure_meter.split("/"))
        if total != Fraction(numerator, denominator):
            raise HumdrumError(
                number, f"bar sums to {total}, expected {self.measure_meter}"
            )
        if not self.parts:
            self.parts.append(Part(label=None, measures=[]))
        self.measures += 1
        self.parts[-1].measures.append(
            Measure(
                number=self.measures,
                time_signature=self.measure_meter,
                chords=self.chords,
                double_bar=line == "==",
            )
        )
        self.chords = []
        self.beat = Fraction(0)
        self.last_bar_line = number
        self.bar_start = True
        self.meter_here = False

    def end(self, number: int) -> None:
        if self.chords:
            if self.last_bar_line is None:
                raise HumdrumError(number, "no barline: a chart ends with ==")
            raise HumdrumError(self.open_line, "chord after the last barline")
        if self.last_bar_line is not None and self.previous != "==":
            if self.previous == "=":
                raise HumdrumError(self.last_bar_line, "last barline must be ==")
            raise HumdrumError(number, "*- must come right after ==")
        self.end_line = number

    def token(self, number: int, line: str) -> None:
        meter = self.meter
        if meter is None:
            raise HumdrumError(number, "no time signature before the first chord")
        if self.tonality is None:
            raise HumdrumError(number, "no key before the first chord")
        match = _TOKEN_RE.fullmatch(line)
        if match is None:
            raise HumdrumError(number, f"unknown token {line!r}")
        duration = _duration(number, match["dur"]) * 4  # in quarter notes
        if match["rest"]:
            chord = Chord(
                beat=self.beat, duration=duration, text=line, root=None, quality=None
            )
        else:
            alternative = None
            if (alt_text := match["alt"]) is not None:
                alt = _CHORD_RE.fullmatch(alt_text)
                if alt is None:
                    raise HumdrumError(number, f"unknown token {line!r}")
                alternative = self.chord(number, alt, duration, alt_text)
                if alt.group("root", "quality", "bass") == match.group(
                    "root", "quality", "bass"
                ):
                    raise HumdrumError(number, "alternative equals the chord")
            fermata = match["fermata"] is not None
            chord = self.chord(number, match, duration, line, fermata, alternative)
        if self.first_chord_line is None:
            self.first_chord_line = number
        if not self.chords:
            self.measure_meter = meter  # the meter in force when the bar starts
            self.open_line = number
        self.bar_start = False
        self.chords.append(chord)
        self.beat += duration

    def chord(
        self,
        number: int,
        match: re.Match[str],
        duration: Fraction,
        text: str,
        fermata: bool = False,
        alternative: Chord | None = None,
    ) -> Chord:
        """The chord a match of _CHORD describes, at the current beat."""
        quality = match["quality"]
        if quality not in QUALITIES:
            raise HumdrumError(number, f"unknown chord quality {quality!r}")
        bass = match["bass"]
        if bass == match["root"]:
            raise HumdrumError(number, "bass equals the root")
        return Chord(
            beat=self.beat,
            duration=duration,
            text=text,
            root=_spell(match["root"]),
            quality=quality,
            bass=_spell(bass) if bass else None,
            alternative=alternative,
            fermata=fermata,
        )

    def chart(self, last_line: int, metadata: bool) -> Chart:
        if self.spine_line is None:
            raise HumdrumError(last_line, "missing **jazz")
        if self.end_line is None:
            raise HumdrumError(last_line, "missing *- (end of the spine)")
        header = self.spine_line
        if self.measures == 0 or self.first_meter is None or self.tonality is None:
            raise HumdrumError(header, "no chord")

        titles = self.references.get("OTL", [])
        if metadata and not titles:
            raise HumdrumError(header, "missing title (!!!OTL)")
        if len(titles) > 1:
            raise HumdrumError(titles[1][0], "more than one title (!!!OTL)")
        if metadata and not self.composers:
            raise HumdrumError(header, "missing composer (!!!COM)")

        return Chart(
            title=titles[0][1] if titles else "",
            composers=[composer for _, composer in self.composers],
            year=self.year(),
            tonality=self.tonality,
            time_signature=self.first_meter,
            parts=self.parts,
            part_order=self.part_order(),
        )

    def part_order(self) -> list[str]:
        """The section list, checked against the body's labels."""
        if self.section_list is None:
            if self.labels:
                raise HumdrumError(self.labels[0][0], "no section list")
            return []
        list_line, items = self.section_list
        body = [label for _, label in self.labels]
        for item in items:
            if item not in body:
                raise HumdrumError(list_line, f"section {item} is listed but absent")
        for line, label in self.labels:
            if label not in items:
                raise HumdrumError(line, f"section {label} is not in the list")
        # An ending belongs to the nearest section before it in the list, markers skipped
        # (they navigate, they are not sections); in the body, it is the first ending of
        # that name after that section.
        for i, item in enumerate(items):
            if not _ENDING_RE.fullmatch(item):
                continue
            before = [x for x in items[:i] if x not in _MARKERS]
            section = before[-1] if before else ""
            if not SECTION_RE.fullmatch(section):
                raise HumdrumError(
                    list_line, f"ending {item} must follow a section in the list"
                )
            if item not in body[body.index(section) + 1 :]:
                raise HumdrumError(
                    list_line, f"ending {item} has no match after section {section}"
                )
        return items

    def year(self) -> int | None:
        years = self.references.get("ODT", [])
        if not years:
            return None
        if len(years) > 1:
            raise HumdrumError(years[1][0], "more than one year (!!!ODT)")
        line, value = years[0]
        if not re.fullmatch(r"[0-9]{4}", value):
            raise HumdrumError(line, f"unreadable year {value!r}")
        # The jazz_sheet year_range check.
        if not 1800 <= int(value) <= 2100:
            raise HumdrumError(line, f"year {value} outside 1800-2100")
        return int(value)


def parse(text: str, *, metadata: bool = True) -> Chart:
    """Read one **jazz file; raise HumdrumError on anything outside the notation.

    metadata=False: a title and composers are not required (a chart a user gives).
    """
    # split, not splitlines: only "\n" ends a line, any other control character is data.
    lines = text.split("\n")
    while lines and lines[-1] == "":
        lines.pop()  # final newlines end the file; any other blank line is refused
    reader = _Reader()
    for number, line in enumerate(lines, start=1):
        reader.read(number, line)
    return reader.chart(last_line=len(lines), metadata=metadata)


def unfold(chart: Chart) -> list[Part]:
    """The parts of `chart` in the order its section list plays them."""
    if not chart.part_order:
        return list(chart.parts)  # no labels: one part, played as written
    labels = [part.label for part in chart.parts]
    # Labels are unique, endings aside. An ending is the first of its name after the
    # nearest section before it in the list, markers skipped: the rule part_order
    # checked, so every lookup below succeeds.
    order: list[Part] = []
    after = 0  # just past the last section played
    for item in chart.part_order:
        ending = _ENDING_RE.fullmatch(item)
        i = labels.index(item, after if ending else 0)
        if not ending and item not in _MARKERS:
            after = i + 1
        order.append(chart.parts[i])
    return order


def strip_extras(text: str) -> str:
    """`text` without comments and without references other than OTL, COM and ODT."""
    return "\n".join(
        line
        for line in text.split("\n")
        if not line.startswith("!!") or _KEPT_REFERENCE_RE.match(line)
    )
