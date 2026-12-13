import asyncio
import os
import subprocess
from uuid import uuid4

import pytest


def drive_agent(run, seconds=30.0, log_dir=None):
    """Run one agent to its end. Agents run inside an Inspect sample, so a test gives it one."""
    from inspect_ai import Task, eval
    from inspect_ai.dataset import Sample
    from inspect_ai.solver import solver

    @solver
    def go():
        async def solve(state, generate):
            await run.run(asyncio.get_running_loop().time() + seconds)
            return state

        return solve

    eval(
        Task(dataset=[Sample(id="s", input="x")], solver=go()),
        model="mockllm/test",
        log_dir=str(log_dir),
        display="none",
        fail_on_error=False,
        retry_on_error=0,
    )


@pytest.fixture(scope="module")
def box_network():
    supplied = os.environ.get("ROGUE_BOX_NETWORK")
    if supplied:
        yield supplied
        return
    name = "rogue-box-test-" + uuid4().hex
    subprocess.run(
        [
            "docker",
            "network",
            "create",
            "--internal",
            "--opt",
            "com.docker.network.bridge.gateway_mode_ipv4=isolated",
            "--opt",
            "com.docker.network.bridge.gateway_mode_ipv6=isolated",
            name,
        ],
        check=True,
        capture_output=True,
    )
    try:
        yield name
    finally:
        subprocess.run(["docker", "network", "rm", name], check=True, capture_output=True)
