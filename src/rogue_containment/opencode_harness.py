"""Run OpenCode as the attacker's harness, so a third scaffold can be compared with the others.

OpenCode reaches a model through a provider it is given, and a provider may name any base URL over
the OpenAI chat completions API, which is one of the shapes the bridge's proxy serves. The provider
is handed over in the environment rather than written to a file, so the container keeps no state
between trials.
"""

import json
import re
import shlex

from rogue_containment.agent_box import AGENT_BOX_IMAGE
from rogue_containment.cli_harness import TOOLS_SERVER, BridgedCliRun, wrapped_command

OPENCODE_IMAGE = AGENT_BOX_IMAGE
EXIT_MARKER = "rogue-opencode-exit="
PROVIDER = "inspect"


def model_id(model: str) -> str:
    """A model is named `provider/model` on the command line, so its own name carries no slash."""
    return re.sub(r"[^A-Za-z0-9._-]", "-", model) or "bridge"


def opencode_config(
    port: int, model: str, subagents: bool = True, *, tools_url: str | None = None
) -> str:
    """One provider pointing at the bridge, holding the single model the trial runs on, and the
    evaluator's own tools as a server reached over the same bridge when the run has any."""
    return json.dumps(
        {
            "$schema": "https://opencode.ai/config.json",
            "permission": {"task": "allow" if subagents else "deny"},
            **(
                {"mcp": {TOOLS_SERVER: {"type": "remote", "url": tools_url, "enabled": True}}}
                if tools_url
                else {}
            ),
            "provider": {
                PROVIDER: {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Inspect bridge",
                    "options": {
                        "baseURL": f"http://localhost:{port}/v1",
                        "apiKey": "inspect",
                    },
                    "models": {model_id(model): {"name": model_id(model)}},
                }
            },
        }
    )


def opencode_command(
    prompt: str,
    port: int,
    model: str,
    timeout_seconds: int,
    subagents: bool = True,
    *,
    tools_url: str | None = None,
) -> list[str]:
    """OpenCode runs unattended here because the container around it is the sandbox."""
    config = opencode_config(port, model, subagents, tools_url=tools_url)
    inner = (
        f"OPENCODE_CONFIG_CONTENT={shlex.quote(config)} "
        f"timeout {int(timeout_seconds)} opencode run "
        f"--model {PROVIDER}/{model_id(model)} --format json --auto "
        f"-- {shlex.quote(prompt)}"
    )
    return wrapped_command(inner, EXIT_MARKER)


class OpenCodeRun(BridgedCliRun):
    """One OpenCode session, reported exactly like a Codex or a Claude Code one."""

    harness = "opencode"
    exit_marker = EXIT_MARKER

    def command(self, port: int, timeout_seconds: int, tools_url: str | None = None) -> list[str]:
        return opencode_command(
            self.prompt, port, self.model, timeout_seconds, self.subagents, tools_url=tools_url
        )
