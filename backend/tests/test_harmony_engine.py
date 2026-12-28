"""harmony.engine: tonal, run by Node, on the adapter's input. Invented progressions.

No double: these tests run the real script and the real tonal (make install puts it in
harmony/node_modules). READINGS pins what the tool uses of tonal's readings: a bump
that changes one fails here first.
"""

import asyncio
import json
import os
from itertools import accumulate
from pathlib import Path

import pytest

from jazzbot.charts.humdrum import QUALITIES, Chart, parse
from jazzbot.harmony.adapter import played
from jazzbot.harmony.engine import MAX_NODES, Analysis, HarmonyError, analyze

# Pitch classes written out here, so the test does not reuse the code's tables.
NATURAL = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
DEGREE = {"1": 0, "2": 2, "3": 4, "4": 5, "5": 7, "6": 9, "7": 11, "9": 2, "11": 5, "13": 9}  # fmt: skip
# tonal's readings that differ from our degrees, accepted as its margins: the degrees
# it drops, and the ones it adds.
MARGINS = {"11": ({"3"}, set()), "7b13": ({"5"}, set()), "7alt": (set(), {"#5", "#9"})}


def pitch(note: str) -> int:
    """A note in either spelling ("B-", "Bb", "F#") as a pitch class."""
    return (
        NATURAL[note[0]] + sum({"#": 1, "b": -1, "-": -1}[c] for c in note[1:])
    ) % 12


def notes(root: str, quality: str) -> set[int]:
    """The pitch classes tonal should give: our degrees (alt is a tag), its margins."""
    dropped, added = MARGINS.get(quality, (set(), set()))
    kept = set(QUALITIES[quality]) - {"alt"} - dropped | added
    return {
        (pitch(root) + DEGREE[d.lstrip("b#")] + d.count("#") - d.count("b")) % 12
        for d in kept
    }


def chart(*body: str) -> Chart:
    return parse(
        "\n".join(["**jazz", "*M4/4", "*C:", *body, "*-"]) + "\n", metadata=False
    )


def run(c: Chart, key: str | None = None) -> Analysis:
    return asyncio.run(analyze(played(c), key))


# An odd invented progression: a ii-V-I in F, then one in Db over a slash chord, a rest.
PROGRESSION = chart(
    "2G:min7", "2C7", "=",
    "1F:maj7", "=",
    "2E-:min7", "2A-7", "=",
    "2D-:maj7/F", "2r", "==",
)  # fmt: skip


@pytest.fixture(scope="module")
def in_c() -> Analysis:
    return run(PROGRESSION, "C major")


# --- The whole vocabulary ----------------------------------------------------

ROOTS = [letter + accidental for letter in "CDEFGAB" for accidental in ("", "-", "#")]


def test_tonal_reads_every_symbol_with_our_notes() -> None:
    # Every quality x 21 roots, alone and over a bass: tonal reads each one with our
    # root, bass and notes, its margins aside. Its output (over 1 MB) is also the
    # large-output case.
    tokens = [f"1{r}{q}" for q in QUALITIES for r in ROOTS]
    tokens += [f"{t}/{'E' if t[1] == 'D' else 'D'}" for t in tokens]
    c = chart(*[line for t in tokens for line in (t, "=")][:-1], "==")

    for p, read in zip(played(c), run(c).chords, strict=True):
        root, quality, bass = p.chord.root, p.chord.quality, p.chord.bass
        assert root is not None and quality is not None
        assert (read["empty"], read["tonic"], read["bass"]) == (False, root, bass or "")
        expected = notes(root, quality) | ({pitch(bass)} if bass else set())
        assert {pitch(n) for n in read["notes"]} == expected, p.chord.text


# --- What tonal gives --------------------------------------------------------


# PROGRESSION read in C major (given) and in tonal's areas: for each chord, each
# context's readings in tonal's order, as (numeral, function, source, chord scale).
READINGS = {
    (0, "C major"): [
        ("ii7/IV", "SD", "related ii", "G dorian"),
        ("v7", "D", "borrowed", "G phrygian"),
    ],
    (0, "F major"): [("ii7", "SD", "diatonic", "G dorian")],
    (1, "C major"): [("V7/IV", "D", "secondary dominant", "C mixolydian")],
    (1, "F major"): [("V7", "D", "diatonic", "C mixolydian")],
    (2, "C major"): [("IVmaj7", "SD", "diatonic", "F lydian")],
    (2, "F major"): [("Imaj7", "T", "diatonic", "F major")],
    (3, "C major"): [("biii7", "", "borrowed", "Eb dorian")],
    (3, "Db major"): [("ii7", "SD", "diatonic", "Eb dorian")],
    (4, "C major"): [("subV7/V", "D", "tritone substitute", "Ab lydian dominant")],
    (4, "Db major"): [("V7", "D", "diatonic", "Ab mixolydian")],
    (5, "C major"): [("bIImaj7", "", "borrowed", "Db lydian")],
    (5, "Db major"): [("Imaj7", "T", "diatonic", "Db major")],
    (6, "C major"): [],  # a rest: no reading
    (6, "Db major"): [],
}


def test_readings_are_pinned(in_c: Analysis) -> None:
    # Every context that holds a chord, never one: the given key and its area.
    out = {
        (i, context): [
            (r["numeral"], r["function"], r["source"], r["chordScale"]) for r in rs
        ]
        for i, contexts in enumerate(in_c.readings)
        for context, rs in contexts.items()
    }
    assert out == READINGS


def test_keys_and_contexts(in_c: Analysis) -> None:
    alone = run(PROGRESSION)

    # Areas and patterns are checked through the tool, in test_analyze_chart.py.
    assert alone.keys == ["F major"] * 3 + ["Db major"] * 4  # the rest keeps Db
    # No key given: only the areas tonal infers.
    assert [set(r) for r in alone.readings] == [{"F major"}] * 3 + [{"Db major"}] * 4
    # The next chord informs a reading: C7 before Fmaj7 resolves (alone it would not).
    assert in_c.readings[1]["C major"][0]["resolution"] == "functioning"


async def gather(*charts: Chart) -> list[Analysis]:
    return list(await asyncio.gather(*(analyze(played(c)) for c in charts)))


def test_durations_reach_tonal() -> None:
    # The same chords in the same order: only how long D7 and C-7 last differs, and
    # tonal weighs each chord by its duration. Two calls at once share nothing.
    a, b = asyncio.run(
        gather(
            chart("1C", "=", "4D7", "2.C:min7", "=", "1F:min7", "=="),
            chart("1C", "=", "2.D7", "4C:min7", "=", "1F:min7", "=="),
        )
    )
    assert (a.keys[0], b.keys[0]) == ("C minor", "C major")


# --- The process -------------------------------------------------------------

ONE = played(chart("1C", "=="))  # never empty: the call must reach Node


def script(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "fake.mjs"
    path.write_text(body)
    return path


NOT_THE_CONTRACT = [
    "process.exit(3);",
    "",  # no output
    "console.log('not json');",
    "process.stdout.write(Buffer.from([0xff]));",  # not UTF-8
    "console.log('{\"tonal\": 1}');",
    # The contract, but no result for the chord sent: mapping by index would break.
    (
        "console.log(JSON.stringify({tonal: '0', chords: [], keys: [], keyAreas: [],"
        " patterns: [], readings: []}));"
    ),
]


@pytest.mark.parametrize("body", NOT_THE_CONTRACT)
def test_a_failed_run_raises_without_node_output(tmp_path: Path, body: str) -> None:
    path = script(tmp_path, "console.error('chord detail'); " + body)
    with pytest.raises(HarmonyError) as excinfo:
        asyncio.run(analyze(ONE, script=path))
    assert "detail" not in str(excinfo.value) and excinfo.value.__cause__ is None


def test_cancelling_kills_node_which_sees_no_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DB_PASSWORD", "dummy-not-a-secret")  # must not reach Node
    out = tmp_path / "out.json"
    path = script(
        tmp_path,
        "import { writeFileSync } from 'node:fs';"
        f"writeFileSync({json.dumps(str(out))}, JSON.stringify([process.pid, process.env]));"
        "setTimeout(() => {}, 60000);",
    )

    async def cancelled() -> None:
        async with asyncio.timeout(2):  # as the tool's own timeout cancels the call
            await analyze(ONE, script=path)

    with pytest.raises(TimeoutError):
        asyncio.run(cancelled())
    pid, env = json.loads(out.read_text())
    assert env == {}
    # Killed and reaped: a zombie would still answer kill(pid, 0).
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_at_most_max_nodes_run_at_once(tmp_path: Path) -> None:
    # One Node holds about 70 MB: past the cap a call waits for a free slot rather
    # than start another.
    log = tmp_path / "log"
    path = script(
        tmp_path,
        "import { appendFileSync } from 'node:fs';"
        f"appendFileSync({json.dumps(str(log))}, '+');"
        f"setTimeout(() => appendFileSync({json.dumps(str(log))}, '-'), 500);",
    )

    async def burst() -> None:
        calls = (analyze(ONE, script=path) for _ in range(MAX_NODES + 2))
        results = await asyncio.gather(*calls, return_exceptions=True)
        assert all(isinstance(r, HarmonyError) for r in results)  # no output

    asyncio.run(burst())
    marks = log.read_text()
    running = list(accumulate(1 if mark == "+" else -1 for mark in marks))
    assert max(running) == MAX_NODES  # capped, yet still in parallel
    assert len(marks) == 2 * (MAX_NODES + 2)  # every call ran, none was dropped


@pytest.mark.parametrize(
    ("node", "error"),
    [(None, "node not found"), ("not a program", "node did not start")],
    ids=["missing", "broken"],
)
def test_a_node_that_cannot_run_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, node: str | None, error: str
) -> None:
    # No node on PATH, or a file named node that the system cannot execute.
    fake = tmp_path / "node"
    if node is not None:
        fake.write_text(node)
        fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(HarmonyError, match=error) as excinfo:
        asyncio.run(analyze(ONE, script=tmp_path / "never_run.mjs"))
    assert excinfo.value.__cause__ is None
