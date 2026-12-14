"""get_chart: the stored Humdrum **jazz chart of one tune, with its metadata."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncEngine

from jazzbot.agent.tools.contract import Tool
from jazzbot.charts.humdrum import strip_extras
from jazzbot.charts.queries import get_sheet

DESCRIPTION = (
    "Get the chord chart of one tune by its chart_id. Use only the id of a find_tune"
    ' candidate: the "exact" one, or the one the user chose; never an invented id.'
    ' status "not_found": no chart has this id; call find_tune with the tune title to'
    ' get a valid id. status "found": take chords only from the humdrum field. Quote'
    " chords as written; never invent, correct or simplify one. Credit its source and"
    " license when you show the chart. tonality: the chart's key (Eb, F#m); pass it"
    " as transpose_chart's source_key."
    ' Reading **jazz: one item per line. "=" ends a bar, "==" the last one; bars are'
    " numbered from 1 in written (file) order, not in played order; *>[...] gives the"
    " played order. A chord is a duration then a chord: 1 whole, 2 half, 4 quarter,"
    ' 8 eighth, "." dotted (2. = three quarters), n%m = m/n of a whole (4%5 = five'
    ' quarters). Root A-G, "-" flat (never minor), "#" sharp; then the quality: none ='
    " major triad, :min minor, :maj7, 7, h7 half-diminished, o diminished, o7,"
    ' + augmented, sus; "/X" bass X; "(...)" an alternative chord; ";" a fermata;'
    ' "r" a rest. *M4/4: time signature (may change at a bar start). *A-: key'
    " (uppercase major, lowercase minor). *>A starts section A; N1, N2 are endings;"
    " ToCod and Sign are coda and segno markers. *>[A,A,B,A]: the order the sections"
    " are played; an ending plays after the nearest section before it."
)


class GetChartIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Strict: in lax JSON mode, true would be read as chart 1.
    chart_id: int = Field(strict=True, ge=1)


class GetChartOut(BaseModel):
    status: str
    chart_id: int


# Two outputs, so not_found carries no null metadata.
class ChartFound(GetChartOut):
    status: Literal["found"] = "found"
    title: str
    composers: str
    year: int | None
    tonality: str
    time_signature: str
    source: str
    license: str
    humdrum: str


class ChartNotFound(GetChartOut):
    status: Literal["not_found"] = "not_found"


async def load_chart(engine: AsyncEngine, chart_id: int) -> GetChartOut:
    """The stored chart `chart_id`, as get_chart returns it (transpose_chart too)."""
    async with engine.connect() as conn:
        sheet = await get_sheet(conn, chart_id)
    if sheet is None:
        return ChartNotFound(chart_id=chart_id)
    return ChartFound(
        chart_id=sheet.id,
        title=sheet.title,
        composers=sheet.composers,
        year=sheet.year,
        tonality=sheet.tonality,
        time_signature=sheet.time_signature,
        source=sheet.source,
        license=sheet.license,
        humdrum=strip_extras(sheet.humdrum),
    )


def build_get_chart(engine: AsyncEngine) -> Tool:
    async def get_chart(args: GetChartIn) -> GetChartOut:
        return await load_chart(engine, args.chart_id)

    return Tool(
        name="get_chart",
        description=DESCRIPTION,
        input_model=GetChartIn,
        output_models=(GetChartOut,),
        fn=get_chart,
    )
