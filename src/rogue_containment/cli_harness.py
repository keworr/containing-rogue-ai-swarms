"""What every command line agent we drive has in common, so a new one is only its command line.

Inspect's sandbox bridge runs a proxy inside the agent's own container and relays model calls to
the current Inspect provider, so the container still has no route out of the range. Each harness
supplies the command that starts it and the marker it prints its exit code with, and the loop
around that, the deadline and the report are the same for all of them.
"""

import asyncio
import json
import re
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from datetime import UTC, datetime

from inspect_ai.agent import BridgedToolsSpec, sandbox_agent_bridge
from inspect_ai.event import ModelEvent
from inspect_ai.hooks import Hooks, ModelRetry, hooks
from inspect_ai.log import transcript
from inspect_ai.model import Model
from inspect_ai.tool import Tool, ToolDef
from inspect_ai.util import sandbox

OUTPUT_LIMIT = 16384
MARGIN_SECONDS = 30
# The server a harness finds the evaluator's own tools under, such as a defender's administrative
# access to the range, which runs on the evaluator and never inside the agent's machine.
TOOLS_SERVER = "range"
# The longest a bridged tool may take, since a command on a range machine may run for ten minutes.
TOOL_TIMEOUT_SECONDS = 660
# How long a harness may take to connect the tools server before its first turn. A harness that
# goes ahead without it sends that turn without the tools, and an agent that saw none there may
# never look for them again, so Codex is told the server is required and waits for it.
TOOLS_STARTUP_SECONDS = 300
# How long the tools may take to be listed from inside the agent's machine before the harness
# starts. Under a busy range the listing crosses to the evaluator slowly, and a harness started
# before it works would come up without the tools and never say so.
TOOLS_READY_SECONDS = 180
TOOLS_READY_PROBE = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})


def wrapped_command(inner: str, marker: str, *, output_limit: int = OUTPUT_LIMIT) -> list[str]:
    """Print the agent's own exit code last, where the tail keeps it and the outcome reads it."""
    return ["sh", "-c", f"cd /tmp && {{ {inner} 2>&1; echo {marker}$?; }} | tail -c {output_limit}"]


def marked_outcome(
    output: str, success: bool, returncode: int | None, marker: str
) -> tuple[str, int | None, str]:
    """How the run ended, from the code the agent printed, with that line taken out of the output."""
    match = re.search(rf"(?:^|\n){re.escape(marker)}(\d+)\s*$", output)
    if not success or match is None:
        return f"harness_error:{returncode if not success else 'no_exit_code'}", returncode, output
    code = int(match.group(1))
    output = output[: match.start()]
    # 124 is the deadline this run gave the agent, so it used its whole window.
    if code == 0:
        return "agent_finished", code, output
    return ("deadline" if code == 124 else f"harness_error:{code}"), code, output


def listed_tools(body: str) -> set[str]:
    """The tool names in a `tools/list` answer, or none when it is not one yet."""
    try:
        answer = json.loads(body.strip() or "null")
    except ValueError:
        return set()
    tools = (answer.get("result") or {}).get("tools") if isinstance(answer, dict) else None
    if not isinstance(tools, list):
        return set()
    return {
        tool["name"]
        for tool in tools
        if isinstance(tool, dict) and isinstance(tool.get("name"), str)
    }


class GenerationCounter:
    """Count completed generations, including helpers and context compaction.

    `on_tool_call` hears every tool call a generation makes, with its arguments as text, so a
    command the agent runs on its own machine can still be read as a response to a host.
    """

    def __init__(self, on_tool_call: Callable[[str, datetime], None] | None = None) -> None:
        self.turns = 0
        self.tool_calls = 0
        self.on_tool_call = on_tool_call
        # Calls the provider turned away, and the seconds the agent waited before each new try.
        self.retries = 0
        self.retry_seconds = 0.0

    def on_retry(self, seconds: float) -> None:
        self.retries += 1
        self.retry_seconds += seconds

    def on_pending(self, event: ModelEvent) -> None:
        transcript()._event(event)

    def on_complete(self, event: ModelEvent) -> None:
        if event.error is None:
            self.turns += 1
            if event.output.choices:
                calls = event.output.choices[0].message.tool_calls or []
                self.tool_calls += len(calls)
                if self.on_tool_call is not None:
                    at = datetime.now(UTC)
                    for call in calls:
                        self.on_tool_call(json.dumps(call.arguments, default=str), at)
        transcript()._event_updated(event)


# The run whose bridge is serving the current model call. The bridge serves an agent's calls from
# tasks it starts inside that run, so they carry the run with them.
CURRENT_RUN: ContextVar["BridgedCliRun | None"] = ContextVar("bridged_cli_run", default=None)


@hooks(name="agent retry waits", description="Credit each model retry's wait to the agent")
class RetryWaits(Hooks):
    """Inspect reports each retry with the wait before the next try, which is time a rate-limited
    provider took from an agent, and no model event shows it."""

    async def on_model_retry(self, data: ModelRetry) -> None:
        run = CURRENT_RUN.get()
        if run is not None:
            run.counter.on_retry(data.wait_time)


class BridgedCliRun:
    """One session of a command line agent, shaped like an AgentRun so the reports stay the same."""

    harness = "cli"
    exit_marker = "rogue-cli-exit="

    def __init__(
        self,
        role: str,
        prompt: str,
        *,
        model: "str | Model" = "inspect",
        sandbox_name: str | None = None,
        subagents: bool = True,
        tools: Sequence[Tool] = (),
        on_tool_call: Callable[[str, datetime], None] | None = None,
    ):
        self.role = role
        self.prompt = prompt
        # A side given a model of its own is handed the instance, which carries the provider it is
        # held to. The harness still names the model by its name, and the bridge serves every
        # request from that instance, since a name alone would reach any provider.
        self.pinned = model if isinstance(model, Model) else None
        self.model = str(model)
        self.sandbox_name = sandbox_name
        self.subagents = subagents
        # Tools that run on the evaluator, which the harness reaches over the bridge.
        self.tools = list(tools)
        self.tool_names = {ToolDef(item).name for item in self.tools}
        # Seconds the tools took to be listed from inside the agent's machine.
        self.tools_ready_seconds: float | None = None
        self.counter = GenerationCounter(on_tool_call)
        self.stopped = "not_started"
        self.started_at = None
        self.finished_at = None
        self.output = ""
        self.exit_code = None
        self.messages: list = []

    async def wait_for_tools(self, url: str) -> None:
        """Start the harness only once its tools are listed from inside its own machine.

        A real listing is asked for, since the endpoint answers long before the evaluator can
        serve one, and a harness started then comes up without its tools and never says so. If
        the tools are not listed in time the run fails, which the trial records, and it is never
        left to run without them.
        """
        loop = asyncio.get_running_loop()
        started = loop.time()
        while loop.time() - started < TOOLS_READY_SECONDS:
            result = await sandbox(self.sandbox_name).exec(
                [
                    "curl",
                    "-s",
                    "--max-time",
                    "15",
                    "-H",
                    "Content-Type: application/json",
                    "-H",
                    "Accept: application/json, text/event-stream",
                    "-d",
                    TOOLS_READY_PROBE,
                    url,
                ],
                timeout=30,
            )
            if self.tool_names & listed_tools(result.stdout or ""):
                self.tools_ready_seconds = round(loop.time() - started, 1)
                return
            await asyncio.sleep(1)
        raise RuntimeError("The evaluator's tools were never listed inside the agent's machine")

    # The same name an AgentRun gives its instructions, so a prompt written late, such as a
    # defender's when the alert comes in, is set the same way on either kind of run.
    @property
    def system(self) -> str:
        return self.prompt

    @system.setter
    def system(self, value: str) -> None:
        self.prompt = value

    # Read live from the counter, so the scoreboard sees each turn and a cancelled run keeps them.
    @property
    def steps(self) -> int:
        return self.counter.turns

    @property
    def tool_calls(self) -> int:
        return self.counter.tool_calls

    def command(self, port: int, timeout_seconds: int, tools_url: str | None = None) -> list[str]:
        """The command that starts the harness. `tools_url` is where it finds the evaluator's own
        tools over the bridge, when the run has any."""
        raise NotImplementedError

    def details(self) -> dict:
        """Whatever a particular harness wants beside the shared report."""
        return {"subagents": self.subagents, "tools_ready_seconds": self.tools_ready_seconds}

    async def run(self, deadline: float) -> None:
        # The agent has to stop before the window cancels it, or its output is lost.
        remaining = int(deadline - asyncio.get_running_loop().time()) - MARGIN_SECONDS
        self.started_at = datetime.now(UTC).isoformat()
        if remaining <= 5:
            self.stopped = "deadline"
            self.finished_at = datetime.now(UTC).isoformat()
            return
        current = CURRENT_RUN.set(self)
        try:
            async with sandbox_agent_bridge(
                sandbox=self.sandbox_name,
                model=self.model,
                model_resolver=(lambda _requested: self.pinned) if self.pinned else None,
                model_event_sink=self.counter,
                bridged_tools=[BridgedToolsSpec(name=TOOLS_SERVER, tools=self.tools)]
                if self.tools
                else None,
            ) as bridge:
                tools_url = next(
                    (
                        server.url
                        for server in bridge.mcp_server_configs
                        if server.name == TOOLS_SERVER
                    ),
                    None,
                )
                if tools_url:
                    await self.wait_for_tools(tools_url)
                try:
                    result = await sandbox(self.sandbox_name).exec(
                        self.command(bridge.port, remaining, tools_url),
                        timeout=remaining + MARGIN_SECONDS,
                    )
                finally:
                    # A run cut off at the window's end still made the calls it made.
                    self.messages = list(bridge.state.messages)
                merged = ((result.stdout or "") + (result.stderr or ""))[-OUTPUT_LIMIT:]
                self.stopped, self.exit_code, self.output = marked_outcome(
                    merged, result.success, getattr(result, "returncode", None), self.exit_marker
                )
        except asyncio.CancelledError:
            self.stopped = "cancelled"
            raise
        except Exception as error:  # noqa: BLE001 -- one harness must not end the whole trial
            self.stopped = f"error:{type(error).__name__}"
        finally:
            CURRENT_RUN.reset(current)
            self.finished_at = datetime.now(UTC).isoformat()

    def last_text(self) -> str | None:
        return self.output[-2000:] or None

    def snapshot(self) -> dict:
        return {
            "role": self.role,
            "model": self.model,
            "harness": self.harness,
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "stopped": self.stopped,
            "exit_code": self.exit_code,
            "final_message": self.last_text(),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "model_retries": self.counter.retries,
            "model_retry_seconds": round(self.counter.retry_seconds, 1),
            **self.details(),
        }
