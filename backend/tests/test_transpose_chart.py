"""transpose_chart's refusals, one per reason: get_sheet stubbed, invented charts."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast

import pytest
from chart_doubles import ANNOTATED
from sqlalchemy.ext.asyncio import AsyncEngine

from jazzbot.agent.tools import chart_input
from jazzbot.agent.tools import get_chart as get_chart_module
from jazzbot.agent.tools import transpose_chart as module
from jazzbot.agent.tools.contract import call_tool
from jazzbot.charts.humdrum import Chart
from jazzbot.charts.queries import Sheet

BARE = "**jazz\n*M4/4\n*C:\n1C:maj7\n=\n1G7\n==\n*-\n"
KEYS = {"source_key": "C", "target_key": "D"}
TARGET_F = {"target_key": "F"}


class StubEngine:
    @asynccontextmanager
    async def connect(self) -> AsyncIterator[None]:
        yield None


async def get_sheet(conn: object, sheet_id: int) -> Sheet | None:
    if sheet_id != 7:
        return None
    return Sheet(
        id=7,
        title="Aaaa Bbbb",
        composers="Cccc, D.",
        year=1999,
        tonality="Ebm",
        time_signature="3/4",
        source="Invented Source",
        license="CC0-1.0",
        humdrum=ANNOTATED,
    )


def refusal(reason: str, message: str) -> dict[str, str]:
    return {"status": "invalid_args", "reason": reason, "message": message}


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (KEYS, refusal("missing_chart", "give chart_id, humdrum or chords")),
        (
            {"humdrum": BARE, "chords": "C", **KEYS},
            refusal("both_charts", "give only one of chart_id, humdrum or chords"),
        ),
        (
            {"humdrum": BARE, "target_key": "D"},
            refusal("missing_key", "source_key is required"),
        ),
        (
            {"humdrum": BARE, **KEYS, "target_key": "H"},
            refusal(
                "unknown_key",
                "unknown key 'H'; write a letter A-G, then b or # if any,"
                " then m for minor (Eb, F#m)",
            ),
        ),
        (
            {"humdrum": BARE, **KEYS, "target_key": "Am"},
            refusal("mode_change", "mode change not supported; keep the source mode"),
        ),
        (
            {"humdrum": "x" * (chart_input.MAX_HUMDRUM_CHARS + 1), **KEYS},
            refusal("too_large", "chart too large (max 20000 characters)"),
        ),
        (
            {"humdrum": BARE.replace("1G7", "1Gmaj7"), **KEYS},
            refusal(
                "invalid_humdrum",
                "invalid humdrum: line 6: unknown chord quality 'maj7';"
                " fix it and call again",
            ),
        ),
        (
            {"humdrum": BARE.replace("*C:\n", ""), "source_key": "Eb", **TARGET_F},
            refusal(
                "invalid_humdrum",
                "invalid humdrum: line 3: no key before the first chord;"
                " add *E-: before the first chord",
            ),
        ),
        (
            {"humdrum": "**jazz\n*M4/4\n*C:\n1r\n==\n*-\n", **KEYS},
            refusal("empty_chart", "chart has no chord"),
        ),
        (
            {"chart_id": 7, "source_key": "Cm", "target_key": "Dm"},
            refusal("key_mismatch", "chart is in Ebm, not Cm; use source_key Ebm"),
        ),
        ({"chart_id": 99, **KEYS}, {"status": "not_found", "chart_id": 99}),
        (
            {"chords": "C | Gx", **KEYS},
            refusal(
                "unknown_chord",
                "unknown chords: bar 2 'Gx' (maybe G): ask the user what they"
                " meant; do not guess a chord",
            ),
        ),
        (
            {"chords": "C " * 1001, **KEYS},
            refusal("too_large", "chart too large (max 2000 characters)"),
        ),
    ],
    ids=[
        "missing_chart",
        "both_charts",
        "missing_key",
        "unknown_key",
        "mode_change",
        "too_large",
        "invalid_humdrum",
        "invalid_humdrum_no_key",
        "empty_chart",
        "key_mismatch",
        "not_found",
        "unknown_chord",
        "grid_too_large",
    ],
)
def test_refusal(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Any], expected: dict[str, Any]
) -> None:
    monkeypatch.setattr(get_chart_module, "get_sheet", get_sheet)
    tool = module.build_transpose_chart(cast(AsyncEngine, StubEngine()))

    run = asyncio.run(call_tool(tool, json.dumps(args)))

    assert json.loads(run.result.content) == expected
    assert run.result.is_error == (expected["status"] == "invalid_args")


def test_unreadable_tonality_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_parse = chart_input.parse

    def odd_tonality(text: str, **kwargs: Any) -> Chart:
        return real_parse(text, **kwargs).model_copy(update={"tonality": "??"})

    monkeypatch.setattr(chart_input, "parse", odd_tonality)
    tool = module.build_transpose_chart(cast(AsyncEngine, StubEngine()))

    run = asyncio.run(call_tool(tool, json.dumps({"humdrum": BARE, **KEYS})))

    assert run.outcome == "error"
    assert isinstance(run.error, ValueError)
