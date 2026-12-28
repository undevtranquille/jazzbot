"""The chart a tool works on, stored or given: what transpose_chart and analyze_chart
share. Each tool keeps its own order: the chart choice, then its keys, then the read."""

from sqlalchemy.ext.asyncio import AsyncEngine

from jazzbot.agent.tools.contract import ToolRefusal
from jazzbot.agent.tools.get_chart import ChartFound, ChartNotFound, load_chart
from jazzbot.charts.grid import GridError, read_grid
from jazzbot.charts.humdrum import Chart, HumdrumError, parse
from jazzbot.charts.transpose import Key, key_line, parse_key

MAX_HUMDRUM_CHARS = 20_000  # a lead sheet is a few hundred short lines
MAX_GRID_CHARS = 2_000  # a typed grid fits in a chat message

# Each says what to do next.
MESSAGES = {
    "missing_chart": "give chart_id, humdrum or chords",
    "both_charts": "give only one of chart_id, humdrum or chords",
    "unknown_key": "unknown key {text!r}; write a letter A-G, then b or # if any,"
    " then m for minor (Eb, F#m)",
    "too_large": "chart too large (max {limit} characters)",
    "invalid_humdrum": "invalid humdrum: {error}; {fix}",
    "empty_chart": "chart has no chord",
    "missing_key": "ask the user the key of this chart (Eb, F#m), then call again",
}


def _refuse(reason: str, **values: object) -> ToolRefusal:
    return ToolRefusal(reason, MESSAGES[reason].format(**values))


def given_chart(chart_id: int | None, humdrum: str | None, chords: str | None) -> str:
    """The chart the user gave, "" if none; exactly one of the three is required. A
    blank one is not given."""
    given = [text for text in (humdrum, chords) if text and text.strip()]
    if len(given) + (chart_id is not None) != 1:
        raise _refuse("both_charts" if given else "missing_chart")
    return given[0] if given else ""


def grid_chart(
    chords: str | None, given: str, key: Key | None
) -> tuple[str, list[str]]:
    """The humdrum to read, and a typed grid's warnings: a grid is read in `key`, which
    only the user can tell. Grid refusals keep the grid's reasons."""
    if not (chords and chords.strip()):
        return given, []
    if key is None:
        raise _refuse("missing_key")
    if len(given) > MAX_GRID_CHARS:
        raise _refuse("too_large", limit=MAX_GRID_CHARS)
    try:
        grid = read_grid(given, key)
    except GridError as exc:
        raise ToolRefusal(exc.reason, str(exc)) from exc
    return grid.text, grid.warnings


def key_arg(text: str | None) -> Key | None:
    """The key a tool was given; None if blank."""
    text = (text or "").strip()
    if not text:
        return None
    if (key := parse_key(text)) is None:
        raise _refuse("unknown_key", text=text)
    return key


async def read_chart(
    engine: AsyncEngine, chart_id: int | None, given: str, key: Key | None = None
) -> tuple[Chart, ChartFound | None] | ChartNotFound:
    """The chart read, with its stored fields if stored. `key`, if the caller knows
    the chart's key, tells a chart with no key line which line to add."""
    if chart_id is not None:
        stored = await load_chart(engine, chart_id)
        if not isinstance(stored, ChartFound):
            return ChartNotFound(chart_id=chart_id)
        # The loader read every stored chart: a failure is a data bug, raised.
        chart, found = parse(stored.humdrum), stored
    elif len(given) > MAX_HUMDRUM_CHARS:
        raise _refuse("too_large", limit=MAX_HUMDRUM_CHARS)
    else:
        try:
            chart, found = parse(given, metadata=False), None
        except HumdrumError as exc:
            fix = "fix it and call again"
            if key is not None and exc.reason == "no key before the first chord":
                fix = f"add {key_line(key)} before the first chord"
            raise _refuse("invalid_humdrum", error=exc, fix=fix) from exc
    if not any(c.root for p in chart.parts for m in p.measures for c in m.chords):
        raise _refuse("empty_chart")
    return chart, found
