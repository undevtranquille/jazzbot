"""analyze_chart: refusals, then what the model reads. Invented charts, the real tonal.

get_sheet is stubbed (no database); tonal is not: it runs through harmony.engine.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from jazzbot.agent.tools import analyze_chart as module
from jazzbot.agent.tools import get_chart as get_chart_module
from jazzbot.agent.tools.contract import ToolRun, call_tool
from jazzbot.charts.humdrum import Chart
from jazzbot.charts.queries import Sheet
from jazzbot.charts.transpose import parse_key, transpose
from jazzbot.harmony.engine import HarmonyError


def chart(key: str, *body: str) -> str:
    return "\n".join(["**jazz", "*M4/4", key, *body, "*-"]) + "\n"


# A ii-V-I in F, then one in Db: two areas, the second foreign to the key line.
TWO_AREAS = chart(
    "*F:", "2G:min7", "2C7", "=", "1F:maj7", "=", "2E-:min7", "2A-7", "=", "1D-:maj7", "=="
)  # fmt: skip
IN_D_FLAT = chart("*D-:", "2E-:min7", "2A-7", "=", "1D-:maj7", "==")
# Played twice (bar is not measure), with a rest, and no pattern for tonal.
REPEATED = "**jazz\n*>[A,A]\n*>A\n*M4/4\n*C:\n1C:maj7\n=\n1A-7\n=\n1r\n==\n*-\n"
REST = chart("*C:", "1r", "==")
HUGE = "x" * (module.MAX_HUMDRUM_CHARS + 1)
# Stored as chart 7: minor, with what tonal is never given, an alternative chord
# (B-7) and a fermata.
MINOR = "**jazz\n*M3/4\n*d:\n2.Eh7(B-7)\n=\n2.A7\n=\n2.D:min6;\n==\n*-\n"
LOST = ["alternatives_lost", "fermatas_lost"]


class StubEngine:
    @asynccontextmanager
    async def connect(self) -> AsyncIterator[None]:
        yield None


async def get_sheet(conn: object, sheet_id: int) -> Sheet | None:
    if sheet_id != 7:
        return None
    return Sheet(
        id=7, title="Aaaa Bbbb", composers="Cccc, D.", year=1999, tonality="Dm",
        time_signature="3/4", source="Invented Source", license="CC0-1.0",
        humdrum="!!!OTL: Aaaa Bbbb\n!!!COM: Cccc, D.\n" + MINOR,  # stored: titled
    )  # fmt: skip


def call(monkeypatch: pytest.MonkeyPatch, **args: Any) -> ToolRun:
    """The tool's run on `args`, as the model would call it."""
    monkeypatch.setattr(get_chart_module, "get_sheet", get_sheet)
    tool = module.build_analyze_chart(cast(AsyncEngine, StubEngine()))
    return asyncio.run(call_tool(tool, json.dumps(args)))


def analysis(monkeypatch: pytest.MonkeyPatch, **args: Any) -> dict[str, Any]:
    run = call(monkeypatch, **args)
    assert run.outcome == "ok", run.result.content
    return cast(dict[str, Any], json.loads(run.result.content))


def numerals(out: dict[str, Any], context: str) -> list[list[str]]:
    """Each chord's numerals in `context`; none where the chord is not read in it."""
    return [
        [r["numeral"] for r in c["readings"].get(context, [])] for c in out["chords"]
    ]


# --- Refusals ----------------------------------------------------------------


def refusal(reason: str, message: str) -> dict[str, str]:
    return {"status": "invalid_args", "reason": reason, "message": message}


MISSING = refusal("missing_chart", "give chart_id or humdrum")
BOTH = refusal("both_charts", "give only one of chart_id or humdrum")
UNKNOWN_H = refusal(
    "unknown_key",
    "unknown key 'H'; write a letter A-G, then b or # if any, then m for minor (Eb, F#m)",
)
TOO_LARGE = refusal("too_large", "chart too large (max 20000 characters)")


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        # One cause each, then two at once: a call gets the first, in this order.
        pytest.param({}, MISSING, id="missing_chart"),
        pytest.param({"humdrum": " \n", "key": "H"}, MISSING, id="blank_is_missing"),
        pytest.param({"chart_id": 7, "humdrum": REST, "key": "H"}, BOTH, id="both"),
        pytest.param({"chart_id": 99, "key": "H"}, UNKNOWN_H, id="key_before_lookup"),
        pytest.param({"humdrum": HUGE, "key": "H"}, UNKNOWN_H, id="key_before_size"),
        pytest.param({"humdrum": HUGE}, TOO_LARGE, id="size_before_reading"),
        pytest.param(
            {"humdrum": REST.replace("1r", "1Cmaj7")},
            refusal(
                "invalid_humdrum",
                "invalid humdrum: line 4: unknown chord quality 'maj7';"
                " fix it and call again",
            ),
            id="invalid_humdrum",
        ),
        pytest.param(
            {"humdrum": REST}, refusal("empty_chart", "chart has no chord"), id="empty"
        ),
        pytest.param(
            {"humdrum": chart("*C:", *["1C", "="] * module.MAX_CHORDS, "1C", "==")},
            refusal(
                "too_many_chords",
                f"chart too long to analyze (max {module.MAX_CHORDS} chords played)",
            ),
            id="too_many_chords",
        ),
        pytest.param(
            # A short file: its section list repeats one bar past the cap.
            {
                "humdrum": "**jazz\n*>["
                + ",".join(["A"] * module.MAX_CHORDS)
                + ",A]\n*>A\n*M4/4\n*C:\n1C\n==\n*-\n"
            },
            refusal(
                "too_many_chords",
                f"chart too long to analyze (max {module.MAX_CHORDS} chords played)",
            ),
            id="too_many_chords_repeated",
        ),
        pytest.param(
            {"chart_id": 99}, {"status": "not_found", "chart_id": 99}, id="not_found"
        ),
    ],
)
def test_refusal(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Any], expected: dict[str, Any]
) -> None:
    run = call(monkeypatch, **args)

    assert json.loads(run.result.content) == expected
    assert run.result.is_error == (expected["status"] == "invalid_args")


# --- What the model reads ----------------------------------------------------


@pytest.mark.parametrize(
    ("args", "key", "basis", "warnings"),
    [
        ({"humdrum": TWO_AREAS}, "F major", "chart", []),
        ({"humdrum": TWO_AREAS, "key": "Db"}, "Db major", "given", ["given_key_differs"]),
        # Same pitch, so not another key. tonal reads names, not pitches: the chart's
        # spelling is kept, since in C# major Ebm7 would read bbiii7.
        ({"humdrum": IN_D_FLAT, "key": "C#"}, "Db major", "given", []),
        ({"chart_id": 7}, "D minor", "chart", ["minor_key", *LOST]),
        ({"chart_id": 7, "key": "Dm"}, "D minor", "given", ["minor_key", *LOST]),
        ({"chart_id": 7, "key": "D"}, "D major", "given", ["given_key_differs", *LOST]),
        ({"humdrum": REPEATED}, "C major", "chart", ["no_cadence"]),
    ],
    ids=["chart", "differs", "same_pitch", "minor", "minor_given", "mode", "no_cadence"],
)  # fmt: skip
def test_the_known_key_and_the_warnings(
    monkeypatch: pytest.MonkeyPatch,
    args: dict[str, Any],
    key: str,
    basis: str,
    warnings: list[str],
) -> None:
    out = analysis(monkeypatch, **args)

    assert (out["key"], out["key_basis"], out["warnings"]) == (key, basis, warnings)
    # Every chord is read in the known key, which comes first.
    assert all(next(iter(c["readings"])) == key for c in out["chords"])


def test_a_chart_is_read_in_its_key_and_in_every_inferred_area(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = analysis(monkeypatch, humdrum=TWO_AREAS)

    # The pinned version: a tonal bump must show up here.
    assert (out["status"], out["chart_id"], out["tonal"]) == (
        "analyzed",
        None,
        "6.20.0",
    )
    assert out["key_areas"] == [
        {"key": "F major", "start": 0, "end": 3},
        {"key": "Db major", "start": 3, "end": 6},
    ]
    # tonal also finds the ii-V and the V-I inside each: a subset, not all of them.
    assert {tuple(p.values()) for p in out["patterns"]} >= {
        ("ii–V–I", 0, 3, "F"),
        ("ii–V–I", 3, 3, "Db"),
    }
    # Inside an area, every reading in both contexts; none is chosen.
    assert [list(c["readings"]) for c in out["chords"]] == [["F major"]] * 3 + [
        ["F major", "Db major"]
    ] * 3
    assert numerals(out, "F major") == [
        ["ii7"], ["V7"], ["Imaj7"], ["bvii7"], ["subV7/ii"], ["bVImaj7"]
    ]  # fmt: skip
    assert numerals(out, "Db major")[3:] == [["ii7"], ["V7"], ["Imaj7"]]
    # tonal's reading, less the chord and the key's scale, which the model has.
    assert out["chords"][3]["readings"]["F major"] == [
        {
            "numeral": "bvii7",
            "degree": "bvii7",
            "function": "",
            "source": "borrowed",
            "chordScale": "Eb dorian",
            "target": "",
            "resolution": "",
        }
    ]


def test_a_given_key_is_read_alongside_the_areas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = analysis(monkeypatch, humdrum=TWO_AREAS, key="Db")

    assert list(out["chords"][0]["readings"]) == ["Db major", "F major"]
    assert numerals(out, "Db major")[:3] == [["ii7/iii"], ["V7/iii"], ["IIImaj7"]]


def test_each_chord_says_where_it_stands_and_a_rest_has_no_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = analysis(monkeypatch, humdrum=REPEATED)

    # index: what key_areas and patterns count; bar: as played; measure: as written.
    assert [
        (c["index"], c["bar"], c["measure"], c["section"], c["symbol"])
        for c in out["chords"]
    ] == [
        (0, 1, 1, "A", "Cmaj7"), (1, 2, 2, "A", "Ab7"), (2, 3, 3, "A", "N.C."),
        (3, 4, 1, "A", "Cmaj7"), (4, 5, 2, "A", "Ab7"), (5, 6, 3, "A", "N.C."),
    ]  # fmt: skip
    assert out["chords"][2]["readings"] == {"C major": []}


def test_the_numerals_do_not_depend_on_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # TWO_AREAS in the 12 major keys, read in its own key: the same numerals and
    # functions. Known exception: in Db and Gb the transposer writes bVI (Bbb, Ebb)
    # without a double flat, as A and D, which tonal reads as #Vmaj7.
    f = parse_key("F")
    assert f is not None
    for name in ["C", "Db", "D", "Eb", "E", "Gb", "G", "Ab", "A", "Bb", "B"]:
        target = parse_key(name)
        assert target is not None
        out = analysis(monkeypatch, humdrum=transpose(TWO_AREAS, f, target))
        own = [
            [(r["numeral"], r["function"]) for r in c["readings"][out["key"]]]
            for c in out["chords"]
        ]
        last = ("#Vmaj7", "") if name in ("Db", "Gb") else ("bVImaj7", "SD")
        assert own == [
            [("ii7", "SD")], [("V7", "D")], [("Imaj7", "T")],
            [("bvii7", "")], [("subV7/ii", "D")], [last],
        ], name  # fmt: skip


# --- Failures and startup -----------------------------------------------------


def test_a_tonal_failure_is_a_tool_error(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fails(*args: object, **kwargs: object) -> None:
        raise HarmonyError("node exited with 1")

    monkeypatch.setattr(module, "analyze", fails)
    run = call(monkeypatch, humdrum=TWO_AREAS)

    assert run.outcome == "error"
    assert isinstance(run.error, HarmonyError)


def test_an_unreadable_tonality_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_parse = module.parse

    def odd_tonality(text: str, **kwargs: Any) -> Chart:
        return real_parse(text, **kwargs).model_copy(update={"tonality": "??"})

    monkeypatch.setattr(module, "parse", odd_tonality)
    run = call(monkeypatch, humdrum=TWO_AREAS)

    assert run.outcome == "error"
    assert isinstance(run.error, ValueError)


@pytest.mark.parametrize("missing", ["node", "analyze.mjs"])
def test_building_fails_without_node_or_the_script(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing: str
) -> None:
    # Checked when the API starts, not at the first question.
    if missing == "node":
        monkeypatch.setenv("PATH", str(tmp_path))  # an empty directory
    else:
        monkeypatch.setattr(module, "SCRIPT", tmp_path / missing)
    with pytest.raises(RuntimeError, match=missing):
        module.build_analyze_chart(cast(AsyncEngine, StubEngine()))
