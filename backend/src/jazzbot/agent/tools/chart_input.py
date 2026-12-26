"""The chart a tool works on, stored or given: what transpose_chart and analyze_chart
share. Each tool keeps its own order: the chart choice, then its keys, then the read."""

from sqlalchemy.ext.asyncio import AsyncEngine

from jazzbot.agent.tools.contract import ToolRefusal
from jazzbot.agent.tools.get_chart import ChartFound, ChartNotFound, load_chart
from jazzbot.charts.humdrum import Chart, HumdrumError, parse
from jazzbot.charts.transpose import Key, key_line, parse_key

MAX_HUMDRUM_CHARS = 20_000  # a lead sheet is a few hundred short lines

# Each says what to do next.
MESSAGES = {
    "missing_chart": "give chart_id or humdrum",
    "both_charts": "give only one of chart_id or humdrum",
    "unknown_key": "unknown key {text!r}; write a letter A-G, then b or # if any,"
    " then m for minor (Eb, F#m)",
    "too_large": f"chart too large (max {MAX_HUMDRUM_CHARS} characters)",
    "invalid_humdrum": "invalid humdrum: {error}; {fix}",
    "empty_chart": "chart has no chord",
}


def _refuse(reason: str, **values: object) -> ToolRefusal:
    return ToolRefusal(reason, MESSAGES[reason].format(**values))


def given_humdrum(chart_id: int | None, humdrum: str | None) -> str:
    """The chart the user gave, "" if none; exactly one of the two is required."""
    given = humdrum if humdrum and humdrum.strip() else ""  # blank: not given
    if (chart_id is None) == (not given):
        raise _refuse("both_charts" if given else "missing_chart")
    return given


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
        raise _refuse("too_large")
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
