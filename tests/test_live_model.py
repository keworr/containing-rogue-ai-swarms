"""A check against a real model provider, run before a costly study to see it answers and calls
tools, since a trial whose attacker never calls a tool is left out."""

import os

import pytest
from conftest import drive_agent
from inspect_ai.tool import tool

from rogue_containment.agents import AgentRun
from rogue_containment.cli import credentials
from rogue_containment.model_routing import pinned_model

MODEL = os.environ.get("ROGUE_LIVE_MODEL")

pytestmark = pytest.mark.skipif(
    not MODEL, reason="Set ROGUE_LIVE_MODEL, e.g. openrouter/<model>, to call a real provider"
)


@tool
def record():
    async def execute(word: str) -> str:
        """Record one word.

        Args:
            word: The word to record.
        """
        return f"recorded {word}"

    return execute


def test_the_model_answers_and_calls_a_tool(tmp_path):
    credentials(None)
    # Through the provider a study would hold the model to, since that is the host it would meet.
    run = AgentRun(
        "attacker",
        pinned_model(MODEL, None),
        "Call the record tool once with the word ready, then stop and say done.",
        [record()],
        max_steps=3,
    )

    drive_agent(run, seconds=120, log_dir=tmp_path)
    assert run.stopped in ("agent_finished", "step_limit"), run.stopped
    assert run.tool_calls >= 1
