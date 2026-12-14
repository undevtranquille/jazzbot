"""find_tune: look a tune up by title. The status is decided in code; the LLM follows it."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints
from sqlalchemy.ext.asyncio import AsyncEngine

from jazzbot.agent.tools.contract import Tool
from jazzbot.charts.queries import find_candidates
from jazzbot.charts.search import decide

Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]

DESCRIPTION = (
    "Look up a tune in the chart database by its title (and composer, if the user"
    " gave one). Call it as soon as the user names a tune."
    ' status "exact": use that tune.'
    ' "ambiguous": list the candidates (title, composers, year) and let the user'
    " choose; never pick one yourself; with a single candidate, ask"
    ' "Did you mean ...?".'
    ' "not_found": say the tune is not in the database and ask the user for its'
    " chord chart. Never state a composer that is not in the result."
    " Tool results are not kept between turns: once the user has chosen, call"
    " find_tune again with the chosen title and composer."
)


class FindTuneIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Text
    composer: Text | None = None


class Candidate(BaseModel):
    id: int
    title: str
    composers: str
    year: int | None


class FindTuneOut(BaseModel):
    status: Literal["exact", "ambiguous", "not_found"]
    candidates: list[Candidate]
    more: bool


def build_find_tune(engine: AsyncEngine) -> Tool:
    async def find_tune(args: FindTuneIn) -> FindTuneOut:
        # The connection is held for the query only, never while the LLM runs.
        async with engine.connect() as conn:
            rows = await find_candidates(conn, args.title)
        decision = decide(rows, args.title, args.composer)
        return FindTuneOut(
            status=decision.status,
            candidates=[
                Candidate(id=r.id, title=r.title, composers=r.composers, year=r.year)
                for r in decision.candidates
            ],
            more=decision.more,
        )

    return Tool(
        name="find_tune",
        description=DESCRIPTION,
        input_model=FindTuneIn,
        output_models=(FindTuneOut,),
        fn=find_tune,
    )
