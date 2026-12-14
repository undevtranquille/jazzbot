"""transpose_chart: a chart, stored or given, in another key; never a lookup."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncEngine

from jazzbot.agent.tools.contract import Tool, ToolRefusal
from jazzbot.agent.tools.get_chart import (
    ChartFound,
    ChartNotFound,
    GetChartOut,
    load_chart,
)
from jazzbot.charts.humdrum import HumdrumError, parse
from jazzbot.charts.transpose import Key, key_line, parse_key, transpose

MAX_HUMDRUM_CHARS = 20_000  # a lead sheet is a few hundred short lines

DESCRIPTION = (
    "Write a chord chart in another key. Call it only when the user wants a chart in"
    " another key, with exactly one of: chart_id (a stored chart, after get_chart) or"
    " humdrum (a chart the user gave, written as **jazz as get_chart's description"
    " explains; no title needed). source_key: the"
    " chart's key, as get_chart's tonality; target_key: same mode. Keys: C, Eb, F#;"
    " m for minor (Bbm). Never call it to find a tune or a key; never transpose chords"
    ' yourself. status "found": get_chart\'s fields, in target_key. "not_found": as'
    ' get_chart. "invalid_args": do what its message says, then call again.'
)

# In the order of the checks: a call gets the first only. Each says what to do next.
MESSAGES = {
    "missing_chart": "give chart_id or humdrum",
    "both_charts": "give only one of chart_id or humdrum",
    "missing_key": "{field} is required",
    "unknown_key": "unknown key {text!r}; write a letter A-G, then b or # if any,"
    " then m for minor (Eb, F#m)",
    "mode_change": "mode change not supported; keep the source mode",
    "too_large": f"chart too large (max {MAX_HUMDRUM_CHARS} characters)",
    "invalid_humdrum": "invalid humdrum: {error}; {fix}",
    "empty_chart": "chart has no chord",
    "key_mismatch": "chart is in {chart}, not {given}; use source_key {chart}",
}


def _refuse(reason: str, **values: object) -> ToolRefusal:
    return ToolRefusal(reason, MESSAGES[reason].format(**values))


def _key(text: str | None, field: str) -> Key:
    text = (text or "").strip()
    if not text:
        raise _refuse("missing_key", field=field)
    if (key := parse_key(text)) is None:
        raise _refuse("unknown_key", text=text)
    return key


class TransposeChartIn(BaseModel):
    # Optional for Pydantic so the tool gives one reason per cause, in order; the
    # schema the model reads still requires both keys.
    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"required": ["source_key", "target_key"]}
    )

    chart_id: int | None = Field(None, strict=True, ge=1)  # as get_chart
    humdrum: str | None = None
    source_key: str | None = None
    target_key: str | None = None


class GivenChart(BaseModel):
    """get_chart's fields for a chart the user gave: the stored metadata is null."""

    status: Literal["found"] = "found"
    chart_id: None = None
    title: None = None
    composers: None = None
    year: None = None
    tonality: str
    time_signature: str
    source: None = None
    license: None = None
    humdrum: str


def build_transpose_chart(engine: AsyncEngine) -> Tool:
    async def transpose_chart(args: TransposeChartIn) -> GetChartOut | GivenChart:
        given = args.humdrum if args.humdrum and args.humdrum.strip() else ""
        if (args.chart_id is None) == (not given):
            raise _refuse("both_charts" if given else "missing_chart")
        source = _key(args.source_key, "source_key")
        target = _key(args.target_key, "target_key")
        if source.minor != target.minor:
            raise _refuse("mode_change")
        out: ChartFound | GivenChart
        if args.chart_id is not None:
            stored = await load_chart(engine, args.chart_id)
            if not isinstance(stored, ChartFound):
                return stored  # not_found, as get_chart
            # The loader read every stored chart: a failure is a data bug, raised.
            out, chart = stored, parse(stored.humdrum)
        elif len(given) > MAX_HUMDRUM_CHARS:
            raise _refuse("too_large")
        else:
            try:
                chart = parse(given, metadata=False)
            except HumdrumError as exc:
                fix = "fix it and call again"
                if exc.reason == "no key before the first chord":
                    fix = f"add {key_line(source)} before the first chord"
                raise _refuse("invalid_humdrum", error=exc, fix=fix) from exc
            out = GivenChart(
                tonality="", time_signature=chart.time_signature, humdrum=given
            )
        if not any(c.root for p in chart.parts for m in p.measures for c in m.chords):
            raise _refuse("empty_chart")
        # Compared by pitch: F# for a chart in Gb is the same key.
        written = parse_key(chart.tonality)
        if written is None:
            # The reader writes the contract's format: this is a bug, not a refusal.
            # An explicit raise, not an assert: python -O would strip an assert.
            raise ValueError("chart tonality not in the contract's format")
        if (written.pitch, written.minor) != (source.pitch, source.minor):
            raise _refuse("key_mismatch", chart=written.name, given=source.name)
        humdrum = transpose(out.humdrum, written, target)
        return out.model_copy(update={"tonality": target.name, "humdrum": humdrum})

    return Tool(
        name="transpose_chart",
        description=DESCRIPTION,
        input_model=TransposeChartIn,
        output_models=(ChartFound, ChartNotFound, GivenChart),
        fn=transpose_chart,
    )
