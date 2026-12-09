"""get_chart's input model, through the tool contract: no database needed."""

import asyncio

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from jazzbot.agent.tools.contract import ToolRun, call_tool
from jazzbot.agent.tools.get_chart import build_get_chart

INVALID = "Error: invalid arguments for 'get_chart': "
FIX = ". Fix the arguments and call the tool again."


def call(arguments: str) -> ToolRun:
    # Nothing listens on port 1: reached only if the arguments were wrongly accepted.
    engine = create_async_engine("postgresql+psycopg://nobody@localhost:1/none")

    async def run() -> ToolRun:
        try:
            return await call_tool(build_get_chart(engine), arguments)
        finally:
            await engine.dispose()

    return asyncio.run(run())


@pytest.mark.parametrize(
    ("arguments", "errors"),
    [
        ("{}", "chart_id: Field required"),
        ('{"chart_id": 0}', "chart_id: Input should be greater than or equal to 1"),
        ('{"chart_id": -1}', "chart_id: Input should be greater than or equal to 1"),
        # Strict: JSON true would otherwise be read as chart 1.
        ('{"chart_id": true}', "chart_id: Input should be a valid integer"),
        ('{"chart_id": "3"}', "chart_id: Input should be a valid integer"),
        ('{"chart_id": 1.5}', "chart_id: Input should be a valid integer"),
        ('{"chart_id": 1, "key": "C"}', "key: Extra inputs are not permitted"),
    ],
    ids=["missing", "zero", "negative", "bool", "string", "float", "extra_field"],
)
def test_invalid_arguments(arguments: str, errors: str) -> None:
    tool_run = call(arguments)

    assert tool_run.outcome == "invalid_args"
    assert tool_run.result.is_error
    assert tool_run.result.content == INVALID + errors + FIX
