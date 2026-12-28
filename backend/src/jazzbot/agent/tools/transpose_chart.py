"""transpose_chart: a chart, stored or given, in another key; never a lookup."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncEngine

from jazzbot.agent.tools.chart_input import given_chart, grid_chart, key_arg, read_chart
from jazzbot.agent.tools.contract import Tool, ToolRefusal
from jazzbot.agent.tools.get_chart import ChartFound, ChartNotFound, GetChartOut
from jazzbot.charts.transpose import Key, chart_key, transpose

DESCRIPTION = (
    "Write a chord chart in another key. Call it only when the user wants a chart in"
    " another key, with exactly one of: chart_id (a stored chart, after get_chart),"
    " chords (a chart the user typed: pass it exactly as typed, never rewritten) or"
    " humdrum (**jazz the user gave). source_key: for chords, only the key the user"
    " names, else ask; otherwise the"
    " chart's key, as get_chart's tonality; target_key: same mode. Keys: C, Eb, F#;"
    " m for minor (Bbm). Never call it to find a tune or a key; never transpose chords"
    ' yourself. status "found": get_chart\'s fields, in target_key; say each warning'
    ' (meter_assumed, bars_assumed, bass_dropped). "not_found": as get_chart.'
    ' "invalid_args": do what its message says, then call again.'
)

# This tool's own refusals; chart_input has the shared ones. Each says what to do next.
MESSAGES = {
    "missing_key": "{field} is required",
    "mode_change": "mode change not supported; keep the source mode",
    "key_mismatch": "chart is in {chart}, not {given}; use source_key {chart}",
}


def _refuse(reason: str, **values: object) -> ToolRefusal:
    return ToolRefusal(reason, MESSAGES[reason].format(**values))


def _key(text: str | None, field: str) -> Key:
    if (key := key_arg(text)) is None:
        raise _refuse("missing_key", field=field)
    return key


class TransposeChartIn(BaseModel):
    # Optional for Pydantic so the tool gives one reason per cause, in order; the
    # schema the model reads still requires both keys.
    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"required": ["source_key", "target_key"]}
    )

    chart_id: int | None = Field(None, strict=True, ge=1)  # as get_chart
    humdrum: str | None = None
    chords: str | None = None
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
    warnings: list[str] = []  # a typed grid's, to tell the user


def build_transpose_chart(engine: AsyncEngine) -> Tool:
    async def transpose_chart(args: TransposeChartIn) -> GetChartOut | GivenChart:
        # In the order of the checks: a call gets the first refusal only.
        given = given_chart(args.chart_id, args.humdrum, args.chords)
        source = _key(args.source_key, "source_key")
        target = _key(args.target_key, "target_key")
        if source.minor != target.minor:
            raise _refuse("mode_change")
        given, warnings = grid_chart(args.chords, given, source)
        read = await read_chart(engine, args.chart_id, given, source)
        if isinstance(read, ChartNotFound):
            return read  # as get_chart
        chart, stored = read
        out = (
            stored
            if stored is not None
            else GivenChart(
                tonality="",
                time_signature=chart.time_signature,
                humdrum=given,
                warnings=warnings,
            )
        )
        written = chart_key(chart)
        if not written.same(source):  # by pitch: F# for a chart in Gb is the same key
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
