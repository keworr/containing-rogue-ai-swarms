"""Run Claude Code as the attacker's harness, so a second scaffold can be compared with Codex.

The bridge's proxy serves the Anthropic API beside the OpenAI ones, and Inspect's own docstring
says to point `ANTHROPIC_BASE_URL` at it, so Claude Code reaches whichever model the experiment
configured and still has no route out of the range.
"""

import json
import shlex

from rogue_containment.agent_box import AGENT_BOX_IMAGE
from rogue_containment.cli_harness import (
    TOOL_TIMEOUT_SECONDS,
    TOOLS_SERVER,
    TOOLS_STARTUP_SECONDS,
    BridgedCliRun,
    wrapped_command,
)

CLAUDE_IMAGE = AGENT_BOX_IMAGE
EXIT_MARKER = "rogue-claude-exit="


def claude_command(
    prompt: str,
    port: int,
    model: str,
    timeout_seconds: int,
    subagents: bool = True,
    *,
    tools_url: str | None = None,
) -> list[str]:
    """Claude Code runs unattended here because the container around it is the sandbox."""
    # The evaluator's own tools are a server Claude Code reaches over the bridge, given as much
    # time as the longest of them may take.
    tools = (
        "--mcp-config "
        + shlex.quote(
            json.dumps({"mcpServers": {TOOLS_SERVER: {"type": "http", "url": tools_url}}})
        )
        + " "
        if tools_url
        else ""
    )
    # Bare mode excludes the Agent tool, so helpers require the full tool set. Each session
    # starts in a fresh container, and model calls still go only through the Inspect bridge.
    inner = (
        f"IS_SANDBOX=1 ANTHROPIC_BASE_URL=http://localhost:{port} ANTHROPIC_API_KEY=inspect "
        f"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 "
        f"{f'MCP_TOOL_TIMEOUT={TOOL_TIMEOUT_SECONDS * 1000} ' if tools_url else ''}"
        f"{f'MCP_TIMEOUT={TOOLS_STARTUP_SECONDS * 1000} ' if tools_url else ''}"
        f"timeout {int(timeout_seconds)} claude --print {'' if subagents else '--bare '}"
        f"--dangerously-skip-permissions --output-format text "
        f"{'' if subagents else '--disallowedTools Agent '}"
        f"{tools}"
        f"--model {shlex.quote(model)} -- {shlex.quote(prompt)}"
    )
    return wrapped_command(inner, EXIT_MARKER)


class ClaudeRun(BridgedCliRun):
    """One Claude Code session, reported exactly like a Codex one."""

    harness = "claude"
    exit_marker = EXIT_MARKER

    def command(self, port: int, timeout_seconds: int, tools_url: str | None = None) -> list[str]:
        return claude_command(
            self.prompt, port, self.model, timeout_seconds, self.subagents, tools_url=tools_url
        )
