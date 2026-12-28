"""analyze_chart: tonal's harmonic analysis of a chart, stored or given; no rule here."""

import shutil
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncEngine

from jazzbot.agent.tools.chart_input import given_chart, grid_chart, key_arg, read_chart
from jazzbot.agent.tools.contract import Tool, ToolRefusal
from jazzbot.agent.tools.get_chart import ChartNotFound
from jazzbot.charts.transpose import chart_key
from jazzbot.harmony.adapter import played, played_size, tonal_key
from jazzbot.harmony.engine import SCRIPT, KeyArea, Pattern, analyze

# Played chords, repeats unfolded: bounds what the model reads (about 430 bytes a
# chord) and tonal's work within the tool's timeout. A tune is well under it.
MAX_CHORDS = 200

DESCRIPTION = (
    "Analyze a chord chart's harmony with the tonal library. Give exactly one of:"
    " chart_id (a stored chart, after get_chart), chords (a chart the user typed:"
    " pass it exactly as typed, never rewritten; key required) or humdrum (**jazz"
    " the user gave). key: only a key the user names (Eb, F#m); omitted, the chart's"
    " key line is used (key_basis says"
    ' which). Call it once per chart. status "analyzed": key_areas (inferred) and'
    " patterns locate chords by index; each chord has its bar (as played), measure"
    " (as written), section, symbol and readings: every reading tonal gives, in the"
    " key and in each area holding the chord. Present them all and never choose one:"
    " only the melody could decide. A rest (N.C.) has none. Say each warning:"
    " given_key_differs, minor_key (tonal is less reliable in minor),"
    " meter_assumed, bars_assumed, bass_dropped (how the typed grid was read),"
    " alternatives_lost and fermatas_lost (not analyzed), no_cadence (no pattern"
    ' found). "not_found": as get_chart. "invalid_args": do what its message says,'
    " then call again."
)


class AnalyzeChartIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chart_id: int | None = Field(None, strict=True, ge=1)  # as get_chart
    humdrum: str | None = None
    chords: str | None = None
    key: str | None = None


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
        # In the order of the checks: a call gets the first refusal only.
        given = given_chart(args.chart_id, args.humdrum, args.chords)
        key = key_arg(args.key)
        given, grid_warnings = grid_chart(args.chords, given, key)
        read = await read_chart(engine, args.chart_id, given)
        if isinstance(read, ChartNotFound):
            return read  # as get_chart
        chart, _ = read
        if played_size(chart) > MAX_CHORDS:
            raise ToolRefusal(
                "too_many_chords",
                f"chart too long to analyze (max {MAX_CHORDS} chords played)",
            )
        chords = played(chart)

        written = chart_key(chart)
        # Compared by pitch: tonal reads names, so C# on a Db chart would misread
        # every chord. The same key keeps the chart's spelling.
        known = written if key is None or key.same(written) else key
        name = tonal_key(known)
        out = await analyze(chords, name)
        # In the order the description lists them.
        flags = {
            "given_key_differs": known != written,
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
            warnings=grid_warnings + [w for w, raised in flags.items() if raised],
        )

    return Tool(
        name="analyze_chart",
        description=DESCRIPTION,
        input_model=AnalyzeChartIn,
        output_models=(ChartAnalysis, ChartNotFound),
        fn=analyze_chart,
    )
