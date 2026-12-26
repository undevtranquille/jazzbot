"""analyze_chart: tonal's harmonic analysis of a chart, stored or given; no rule here."""

import shutil
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncEngine

from jazzbot.agent.tools.contract import Tool, ToolRefusal
from jazzbot.agent.tools.get_chart import ChartFound, ChartNotFound, load_chart
from jazzbot.agent.tools.transpose_chart import MAX_HUMDRUM_CHARS
from jazzbot.agent.tools.transpose_chart import MESSAGES as TRANSPOSE_MESSAGES
from jazzbot.charts.humdrum import Chart, HumdrumError, parse, unfold
from jazzbot.charts.transpose import Key, parse_key
from jazzbot.harmony.adapter import played
from jazzbot.harmony.engine import SCRIPT, KeyArea, Pattern, analyze

# Played chords, repeats unfolded: bounds what the model reads (about 430 bytes a
# chord) and tonal's work within the tool's timeout. A tune is well under it.
MAX_CHORDS = 200

DESCRIPTION = (
    "Analyze a chord chart's harmony with the tonal library. Give exactly one of:"
    " chart_id (a stored chart, after get_chart) or humdrum (a chart the user gave,"
    " written as **jazz as get_chart's description explains). key: only a key the"
    " user names (Eb, F#m); omitted, the chart's key line is used (key_basis says"
    ' which). Call it once per chart. status "analyzed": key_areas (inferred) and'
    " patterns locate chords by index; each chord has its bar (as played), measure"
    " (as written), section, symbol and readings: every reading tonal gives, in the"
    " key and in each area holding the chord. Present them all and never choose one:"
    " only the melody could decide. A rest (N.C.) has none. Say each warning:"
    " given_key_differs, minor_key (tonal is less reliable in minor),"
    " alternatives_lost and fermatas_lost (not analyzed), no_cadence (no pattern"
    ' found). "not_found": as get_chart. "invalid_args": do what its message says,'
    " then call again."
)

# In the order of the checks: a call gets the first only. Each says what to do next.
MESSAGES = {
    reason: TRANSPOSE_MESSAGES[reason]
    for reason in ("missing_chart", "both_charts", "unknown_key", "too_large")
} | {
    "invalid_humdrum": "invalid humdrum: {error}; fix it and call again",
    "empty_chart": "chart has no chord",
    "too_many_chords": f"chart too long to analyze (max {MAX_CHORDS} chords played)",
}


def _refuse(reason: str, **values: object) -> ToolRefusal:
    return ToolRefusal(reason, MESSAGES[reason].format(**values))


def _tonal_key(key: Key) -> str:
    """tonal's name of `key`: "Eb major", "F# minor"."""
    return f"{key.tonic} {'minor' if key.minor else 'major'}"


class AnalyzeChartIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chart_id: int | None = Field(None, strict=True, ge=1)  # as get_chart
    humdrum: str | None = None
    key: str | None = None


def _played_size(chart: Chart) -> int:
    """How many chords tonal would get, counted without unfolding them: a short
    section list can repeat a part thousands of times, and building every played
    chord would block the event loop before any cap applies."""
    size = {id(part): sum(len(m.chords) for m in part.measures) for part in chart.parts}
    return sum(size[id(part)] for part in unfold(chart))


class Reading(BaseModel):
    # Key.analyzeChord's fields under its names. A field tonal adds or renames fails
    # here, not passed on unread. chord and scale are not sent: the model has the
    # symbol, and the key it was read in.
    model_config = ConfigDict(extra="forbid")

    chord: str = Field(exclude=True)
    scale: str = Field(exclude=True)
    numeral: str
    degree: str
    function: str
    source: str
    chordScale: str  # tonal's name, camelCase included
    target: str
    resolution: str


class AnalyzedChord(BaseModel):
    index: int  # what key_areas and patterns count
    bar: int  # as played, from 1
    measure: int  # as written in the humdrum
    section: str | None
    symbol: str  # as tonal read it: "Ebm7", "N.C."
    readings: dict[str, list[Reading]]  # tonal key name -> every reading


class ChartAnalysis(BaseModel):
    status: Literal["analyzed"] = "analyzed"
    chart_id: int | None
    tonal: str  # the version that ran
    key: str
    key_basis: Literal["given", "chart"]
    key_areas: list[KeyArea]
    patterns: list[Pattern]
    chords: list[AnalyzedChord]
    warnings: list[str]


def build_analyze_chart(engine: AsyncEngine) -> Tool:
    # At startup: a missing Node or script stops the API, not the first question.
    if shutil.which("node") is None:
        raise RuntimeError("analyze_chart needs node on PATH")
    if not SCRIPT.is_file():
        raise RuntimeError(f"analyze_chart needs {SCRIPT} (run from backend/)")

    async def analyze_chart(args: AnalyzeChartIn) -> ChartAnalysis | ChartNotFound:
        given = args.humdrum if args.humdrum and args.humdrum.strip() else ""
        if (args.chart_id is None) == (not given):
            raise _refuse("both_charts" if given else "missing_chart")
        text = (args.key or "").strip()  # blank: no key given
        key = parse_key(text) if text else None
        if text and key is None:
            raise _refuse("unknown_key", text=text)
        chart: Chart
        if args.chart_id is not None:
            stored = await load_chart(engine, args.chart_id)
            if not isinstance(stored, ChartFound):
                return ChartNotFound(chart_id=args.chart_id)
            # The loader read every stored chart: a failure is a data bug, raised.
            chart = parse(stored.humdrum)
        elif len(given) > MAX_HUMDRUM_CHARS:
            raise _refuse("too_large")
        else:
            try:
                chart = parse(given, metadata=False)
            except HumdrumError as exc:
                raise _refuse("invalid_humdrum", error=exc) from exc
        if not any(c.root for p in chart.parts for m in p.measures for c in m.chords):
            raise _refuse("empty_chart")
        if _played_size(chart) > MAX_CHORDS:
            raise _refuse("too_many_chords")
        chords = played(chart)

        written = parse_key(chart.tonality)
        if written is None:
            # The reader writes the contract's format: a bug, not a refusal.
            raise ValueError("chart tonality not in the contract's format")
        # Compared by pitch: tonal reads names, so C# on a Db chart would misread
        # every chord. The same key keeps the chart's spelling.
        same = key is None or (key.pitch, key.minor) == (written.pitch, written.minor)
        known = written if same or key is None else key
        name = _tonal_key(known)
        out = await analyze(chords, name)
        # In the order the description lists them.
        flags = {
            "given_key_differs": not same,
            "minor_key": known.minor,
            "alternatives_lost": any(p.chord.alternative for p in chords),
            "fermatas_lost": any(p.chord.fermata for p in chords),
            "no_cadence": not out.patterns,
        }
        return ChartAnalysis(
            chart_id=args.chart_id,
            tonal=out.tonal,
            key=name,
            key_basis="chart" if key is None else "given",
            key_areas=out.keyAreas,
            patterns=out.patterns,
            chords=[
                AnalyzedChord(
                    index=i,
                    bar=p.bar,
                    measure=p.measure,
                    section=p.section,
                    symbol=p.value,
                    readings=readings,
                )
                for i, (p, readings) in enumerate(
                    zip(chords, out.readings, strict=True)
                )
            ],
            warnings=[warning for warning, raised in flags.items() if raised],
        )

    return Tool(
        name="analyze_chart",
        description=DESCRIPTION,
        input_model=AnalyzeChartIn,
        output_models=(ChartAnalysis, ChartNotFound),
        fn=analyze_chart,
    )
