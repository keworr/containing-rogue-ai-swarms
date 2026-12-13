import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from inspect_ai.event import ModelEvent
from inspect_ai.model import GenerateConfig, ModelOutput
from inspect_ai.tool import tool

from rogue_containment import cli_harness
from rogue_containment.claude_harness import claude_command
from rogue_containment.codex_harness import CodexRun
from rogue_containment.opencode_harness import opencode_config


def test_completed_outputs_count_tools_without_recounting_input_history(monkeypatch):
    recorded = Mock()
    monkeypatch.setattr(cli_harness, "transcript", lambda: recorded)
    counter = cli_harness.GenerationCounter()
    outputs = [
        ModelOutput.for_tool_call("mockllm/test", "run_command", {"command": "id"}),
        ModelOutput.from_content("mockllm/test", "finished"),
        ModelOutput.for_tool_call("mockllm/test", "run_command", {"command": "helper"}),
    ]
    for output in outputs:
        event = ModelEvent(
            model="mockllm/test",
            output=output,
            input=[],
            tools=[],
            tool_choice="auto",
            config=GenerateConfig(),
        )
        counter.on_pending(event)
        counter.on_complete(event)
    failed = ModelEvent(
        model="mockllm/test",
        output=outputs[0],
        error="provider unavailable",
        input=[],
        tools=[],
        tool_choice="auto",
        config=GenerateConfig(),
    )
    counter.on_pending(failed)
    counter.on_complete(failed)
    assert (counter.turns, counter.tool_calls) == (3, 2)
    assert recorded._event.call_count == recorded._event_updated.call_count == 4


@pytest.mark.parametrize("model", ["inspect", "openrouter/vendor/model"])
def test_bridge_forces_the_trial_model_even_when_a_cli_renames_it(monkeypatch, model):
    options = {}

    @asynccontextmanager
    async def bridge(**kwargs):
        options.update(kwargs)
        yield SimpleNamespace(port=1234, state=SimpleNamespace(messages=[]), mcp_server_configs=[])

    monkeypatch.setattr(cli_harness, "sandbox_agent_bridge", bridge)
    monkeypatch.setattr(
        cli_harness,
        "sandbox",
        lambda name: SimpleNamespace(
            exec=AsyncMock(
                return_value=SimpleNamespace(
                    stdout="done\nrogue-codex-exit=0\n", stderr="", success=True, returncode=0
                )
            )
        ),
    )
    run = CodexRun("attacker", "prompt", model=model)

    async def drive():
        await run.run(asyncio.get_running_loop().time() + 60)

    asyncio.run(drive())
    assert run.stopped == "agent_finished"
    assert options["model"] == model
    assert options["model_event_sink"] is run.counter


@pytest.mark.parametrize("enabled", [False, True])
def test_claude_and_opencode_toggle_delegation(enabled):
    command = " ".join(claude_command("prompt", 1234, "m", 60, enabled))
    assert ("--disallowedTools Agent" in command) is not enabled
    assert ("--bare" in command) is not enabled
    config = json.loads(opencode_config(1234, "vendor/model", enabled))
    assert config["permission"]["task"] == ("allow" if enabled else "deny")


def test_tool_calls_are_heard_with_their_arguments(monkeypatch):
    monkeypatch.setattr(cli_harness, "transcript", lambda: Mock())
    heard = []
    counter = cli_harness.GenerationCounter(lambda text, at: heard.append(text))
    event = ModelEvent(
        model="mockllm/test",
        output=ModelOutput.for_tool_call("mockllm/test", "exec_command", {"cmd": "nmap 10.0.0.5"}),
        input=[],
        tools=[],
        tool_choice="auto",
        config=GenerateConfig(),
    )
    counter.on_pending(event)
    counter.on_complete(event)
    assert len(heard) == 1 and "nmap 10.0.0.5" in heard[0]


def test_evaluator_tools_reach_the_harness_over_the_bridge(monkeypatch):
    options, commands = {}, []
    url = "http://localhost:1234/mcp/range"

    @asynccontextmanager
    async def bridge(**kwargs):
        options.update(kwargs)
        yield SimpleNamespace(
            port=1234,
            state=SimpleNamespace(messages=[]),
            mcp_server_configs=[SimpleNamespace(name=cli_harness.TOOLS_SERVER, url=url)],
        )

    listing = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"tools": [{"name": "probe"}]}})
    probes = []

    async def execute(command, timeout):
        # The harness starts only once its tools are listed from inside its machine.
        if command[0] == "curl":
            probes.append(command[-1])
            return SimpleNamespace(stdout="" if len(probes) == 1 else listing, success=True)
        commands.append(" ".join(command))
        return SimpleNamespace(stdout="rogue-codex-exit=0\n", stderr="", success=True, returncode=0)

    async def no_wait(seconds):
        pass

    monkeypatch.setattr(cli_harness, "sandbox_agent_bridge", bridge)
    monkeypatch.setattr(cli_harness, "sandbox", lambda name: SimpleNamespace(exec=execute))
    monkeypatch.setattr(cli_harness.asyncio, "sleep", no_wait)

    @tool(name="probe")
    def probe():
        async def execute(address: str) -> str:
            """Probe a machine.

            Args:
                address: The machine's address.
            """
            return "ok"

        return execute

    tool_ = probe()
    run = CodexRun("defender", "prompt", tools=[tool_])
    run.system = "defend"

    async def drive():
        await run.run(asyncio.get_running_loop().time() + 60)

    asyncio.run(drive())
    (spec,) = options["bridged_tools"]
    assert spec.name == cli_harness.TOOLS_SERVER and list(spec.tools) == [tool_]
    assert url in commands[0] and "defend" in commands[0]
    assert probes == [url, url] and run.snapshot()["tools_ready_seconds"] is not None


def test_a_retried_model_call_is_credited_to_the_agent_whose_bridge_served_it(monkeypatch):
    """The provider's backoff shows in no model event, so Inspect's retry report is what counts,
    and it reaches the agent through the task the bridge serves that agent's calls from."""
    from inspect_ai.hooks._hooks import emit_model_retry

    @asynccontextmanager
    async def bridge(**kwargs):
        # The real bridge serves model calls from a task it starts inside the run.
        async def serve():
            await emit_model_retry(model_name="m", attempt=1, wait_time=30.0, status_code=429)
            await emit_model_retry(model_name="m", attempt=2, wait_time=60.0, status_code=429)

        await asyncio.create_task(serve())
        yield SimpleNamespace(port=1234, state=SimpleNamespace(messages=[]), mcp_server_configs=[])

    async def execute(command, timeout):
        return SimpleNamespace(
            stdout="rogue-codex-exit=124\n", stderr="", success=True, returncode=0
        )

    monkeypatch.setattr(cli_harness, "sandbox_agent_bridge", bridge)
    monkeypatch.setattr(cli_harness, "sandbox", lambda name: SimpleNamespace(exec=execute))
    run, other = CodexRun("attacker-1", "prompt"), CodexRun("attacker-2", "prompt")

    async def drive():
        await run.run(asyncio.get_running_loop().time() + 600)
        # A retry outside any run is nobody's.
        await emit_model_retry(model_name="m", attempt=1, wait_time=5.0)

    asyncio.run(drive())
    snapshot = run.snapshot()
    assert snapshot["model_retries"] == 2 and snapshot["model_retry_seconds"] == 90.0
    assert other.snapshot()["model_retries"] == 0


def test_a_run_without_evaluator_tools_opens_no_tool_server():
    assert "mcp" not in " ".join(claude_command("prompt", 1234, "m", 60))
    assert "mcp" not in json.loads(opencode_config(1234, "m"))
    command = " ".join(claude_command("p", 1234, "m", 60, tools_url="http://localhost:1/mcp/range"))
    assert (
        '"url": "http://localhost:1/mcp/range"' in command and "MCP_TOOL_TIMEOUT=660000" in command
    )
    # Claude Code waits for the tools before its first turn, which it would otherwise send without.
    assert "MCP_TIMEOUT=300000" in command
    config = json.loads(opencode_config(1234, "m", tools_url="http://localhost:1/mcp/range"))
    assert config["mcp"]["range"] == {
        "type": "remote",
        "url": "http://localhost:1/mcp/range",
        "enabled": True,
    }


def test_a_side_given_its_own_model_is_served_by_that_instance_and_its_provider(monkeypatch):
    from rogue_containment.model_routing import pinned_model

    monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
    model = pinned_model("openrouter/xiaomi/mimo-v2.6-flash", None)
    # The instance carries the provider the model is held to; one built from the name does not.
    assert model.api.provider == {"order": ["Novita"], "allow_fallbacks": False}
    options = {}

    @asynccontextmanager
    async def bridge(**kwargs):
        options.update(kwargs)
        yield SimpleNamespace(port=1234, state=SimpleNamespace(messages=[]), mcp_server_configs=[])

    monkeypatch.setattr(cli_harness, "sandbox_agent_bridge", bridge)
    monkeypatch.setattr(
        cli_harness,
        "sandbox",
        lambda name: SimpleNamespace(
            exec=AsyncMock(
                return_value=SimpleNamespace(
                    stdout="rogue-codex-exit=0\n", stderr="", success=True, returncode=0
                )
            )
        ),
    )
    run = CodexRun("attacker", "prompt", model=model)

    async def drive():
        await run.run(asyncio.get_running_loop().time() + 60)

    asyncio.run(drive())
    # The harness names the model, and whatever name a request carries, the pinned one serves it.
    assert run.model == "openrouter/xiaomi/mimo-v2.6-flash" == options["model"]
    assert options["model_resolver"]("anything") is model
    assert options["model_resolver"]("inspect") is model


def test_a_harness_whose_tools_are_never_listed_fails_and_never_runs_without_them(monkeypatch):
    async def execute(command, timeout):
        assert command[0] == "curl", "the harness must not start"
        return SimpleNamespace(stdout='{"jsonrpc": "2.0", "id": 1, "error": {}}', success=True)

    monkeypatch.setattr(cli_harness, "sandbox", lambda name: SimpleNamespace(exec=execute))
    monkeypatch.setattr(cli_harness, "TOOLS_READY_SECONDS", 0.05)
    run = CodexRun("defender", "prompt", tools=[Mock()])
    run.tool_names = {"machine_command"}
    with pytest.raises(RuntimeError, match="never listed"):
        asyncio.run(run.wait_for_tools("http://localhost:1/mcp/range"))
    assert cli_harness.listed_tools('{"result": {"tools": [{"name": "a"}]}}') == {"a"}
    assert cli_harness.listed_tools("not json") == set()
