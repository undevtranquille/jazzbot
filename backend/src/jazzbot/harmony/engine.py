"""tonal, run by Node: one process per call, its output unchanged."""

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from jazzbot.harmony.adapter import Played

# Relative to the working directory, like config/ and prompts/: the package is
# installed non-editable in the image, so __file__ is not next to harmony/node_modules.
SCRIPT = Path("harmony/analyze.mjs")
# Per API process. One Node peaks at about 70 MB: 50 calls at once would take 3.5 GB.
# Past this many, a call waits its turn, inside the tool's 10 s timeout: 50 queued
# calls take about 50 / 4 x 0.4 s = 5 s. A fixed number: the limit is memory, and a
# container's cpu_count() reports the host's cores.
MAX_NODES = 4
_NODES = asyncio.Semaphore(MAX_NODES)


class HarmonyError(Exception):
    """tonal gave no answer: the cause only, never the input or Node's output."""


class KeyArea(BaseModel):
    key: str
    start: int
    end: int  # exclusive: indexes into the chords sent


class Pattern(BaseModel):
    # Extra fields are dropped: a pattern's aliases, some of them real tune titles,
    # never get past this model.
    model_config = ConfigDict(extra="ignore")

    name: str
    start: int
    length: int
    tonic: str


class Analysis(BaseModel):
    """tonal's outputs under tonal's names. Every list is by index into the chords."""

    # A field tonal adds fails here: the change is seen, not passed on unread.
    model_config = ConfigDict(extra="forbid")

    tonal: str  # the version that ran
    chords: list[dict[str, Any]]  # Chord.get, as is
    keys: list[str]
    keyAreas: list[KeyArea]  # tonal's name, camelCase included
    patterns: list[Pattern]
    readings: list[dict[str, list[dict[str, Any]]]]  # context -> Key.analyzeChord


async def analyze(
    played: list[Played], key: str | None = None, *, script: Path = SCRIPT
) -> Analysis:
    """tonal's analysis of `played`, read in `key` too if given.

    tonal gives no reading in a key it does not know: the caller validates `key`. The
    caller bounds the time: a cancelled call kills Node.
    """
    # Looked up here: with an empty environment, the child would search no PATH.
    node = shutil.which("node")
    if node is None:
        raise HarmonyError("node not found")
    request = json.dumps({"chords": [p.as_tonal() for p in played], "key": key})
    async with _NODES:  # released only once Node is reaped
        try:
            process = await asyncio.create_subprocess_exec(
                node,
                script,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,  # may quote the chords: never kept
                env={},  # no secret of the API, and no NODE_OPTIONS, reaches Node
            )
        except OSError:
            raise HarmonyError("node did not start") from None
        try:
            out, _ = await process.communicate(request.encode())
        finally:
            # A timeout or a cancelled request cancels communicate(): kill, then reap,
            # so no Node outlives its call.
            if process.returncode is None:
                process.kill()
                await process.wait()
    if process.returncode != 0:
        raise HarmonyError(f"node exited with {process.returncode}")
    try:
        analysis = Analysis.model_validate_json(out)
    except ValidationError:
        raise HarmonyError("output is not the contract") from None  # never the output
    # Results map back by index: one of each per chord sent, or none is usable.
    sizes = {len(analysis.chords), len(analysis.keys), len(analysis.readings)}
    if sizes != {len(played)}:
        raise HarmonyError("output does not match the chords sent")
    return analysis
