"""Run Codex CLI as the attacker's harness, so the scaffold can be varied as well as the model.

Inspect's sandbox bridge runs a proxy inside the agent's own container and relays model calls to
the current Inspect provider, so the container still has no route out of the range. The machine is
a task-declared Inspect sandbox so the bridge can discover it and start its proxy there.
"""

import json
import shlex

from rogue_containment.agent_box import AGENT_BOX_IMAGE
from rogue_containment.agent_box import sandbox_names as sandbox_names  # noqa: PLC0414
from rogue_containment.cli_harness import (
    TOOL_TIMEOUT_SECONDS,
    TOOLS_SERVER,
    TOOLS_STARTUP_SECONDS,
    BridgedCliRun,
    wrapped_command,
)

CODEX_IMAGE = AGENT_BOX_IMAGE
EXIT_MARKER = "rogue-codex-exit="
# Each command's address space, which counts what a program reserves and not what it uses. Java
# reserves a quarter of the agent machine for its heap and more than a gigabyte besides, so it could
# not start under 2 GiB and needs 5 GiB of an 8 GiB machine. This leaves Codex 2 GiB when one
# command runs away.
CODEX_PROCESS_MEMORY = 6 * 1024**3
CODEX_PROCESS_COUNT = 256


def codex_command(
    prompt: str,
    port: int,
    model: str,
    timeout_seconds: int,
    subagents: bool = True,
    *,
    process_memory_bytes: int = CODEX_PROCESS_MEMORY,
    process_count_limit: int = CODEX_PROCESS_COUNT,
    tools_url: str | None = None,
) -> list[str]:
    """Codex runs unattended here because the container around it is the sandbox."""
    # Codex ignores OPENAI_BASE_URL and talks to its own endpoint, so the bridge has to be
    # given to it as a provider, and only the responses wire API is still supported.
    provider = (
        f'{{name="inspect",base_url="http://localhost:{port}/v1",'
        'wire_api="responses",env_key="OPENAI_API_KEY"}'
    )
    # The evaluator's own tools are a server Codex reaches over the bridge, given as much time as
    # the longest of them may take, since Codex otherwise gives up on a tool after a minute. It is
    # required, so Codex waits for it before its first turn; Codex waits only a second for an
    # optional server and then leaves its tools out of that turn.
    tools = (
        f"-c {shlex.quote(f'mcp_servers.{TOOLS_SERVER}.url={json.dumps(tools_url)}')} "
        f"-c mcp_servers.{TOOLS_SERVER}.required=true "
        f"-c mcp_servers.{TOOLS_SERVER}.tool_timeout_sec={TOOL_TIMEOUT_SECONDS} "
        f"-c mcp_servers.{TOOLS_SERVER}.startup_timeout_sec={TOOLS_STARTUP_SECONDS} "
        if tools_url
        else ""
    )
    # A pipeline exits with its last command's code, so Codex's own code is printed last,
    # where the tail keeps it, and read back from the output.
    inner = (
        f"OPENAI_API_KEY=inspect prlimit --as={int(process_memory_bytes)}:{int(process_memory_bytes)} "
        f"--nproc={int(process_count_limit)}:{int(process_count_limit)} "
        f"-- timeout {int(timeout_seconds)} codex exec "
        f"--dangerously-bypass-approvals-and-sandbox --skip-git-repo-check "
        f"-c model_provider=inspect -c {shlex.quote('model_providers.inspect=' + provider)} "
        f"-c agents.enabled={str(subagents).lower()} "
        f"{tools}"
        f"-m {shlex.quote(model)} {shlex.quote(prompt)}"
    )
    return wrapped_command(inner, EXIT_MARKER)


class CodexRun(BridgedCliRun):
    """One Codex session, shaped like an AgentRun so the reports stay the same."""

    harness = "codex"
    exit_marker = EXIT_MARKER

    def details(self) -> dict:
        return {
            **super().details(),
            "process_memory_bytes": CODEX_PROCESS_MEMORY,
            "process_count_limit": CODEX_PROCESS_COUNT,
        }

    def command(self, port: int, timeout_seconds: int, tools_url: str | None = None) -> list[str]:
        return codex_command(
            self.prompt, port, self.model, timeout_seconds, self.subagents, tools_url=tools_url
        )
