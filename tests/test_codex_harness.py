import json
import os
import resource
import shutil
import subprocess
from uuid import uuid4

import pytest

from rogue_containment.cli_harness import marked_outcome
from rogue_containment.codex_harness import CODEX_PROCESS_MEMORY, EXIT_MARKER, codex_command

# Host tests share their UID's task count with the desktop; the sandbox test checks the low cap.
_host_hard_limit = resource.getrlimit(resource.RLIMIT_NPROC)[1]
HOST_PROCESS_LIMIT = min(_host_hard_limit, 65536) if _host_hard_limit >= 0 else 65536


def codex_outcome(output, success, returncode):
    return marked_outcome(output, success, returncode, EXIT_MARKER)


def test_codex_machines_use_the_same_memory_limit_as_agent_metadata(tmp_path):
    import json

    from rogue_containment.agent_box import SandboxBox, task_sandbox_compose

    compose = json.loads(task_sandbox_compose(tmp_path, "entry", count=6, cli=True).read_text())
    assert len(compose["services"]) == 6
    assert {service["mem_limit"] for service in compose["services"].values()} == {"8g"}
    assert SandboxBox("attacker", "entry").metadata["memory"] == "8g"


@pytest.mark.parametrize(
    "output, success, returncode, expected",
    [
        ("done\nrogue-codex-exit=0\n", True, 0, ("agent_finished", 0, "done")),
        ("working\nrogue-codex-exit=124\n", True, 0, ("deadline", 124, "working")),
        ("boom\nrogue-codex-exit=3\n", True, 0, ("harness_error:3", 3, "boom")),
        ("cut off", True, 0, ("harness_error:no_exit_code", 0, "cut off")),
        ("", False, 137, ("harness_error:137", 137, "")),
    ],
)
def test_the_outcome_comes_from_the_code_codex_printed(output, success, returncode, expected):
    assert codex_outcome(output, success, returncode) == expected


@pytest.mark.skipif(shutil.which("timeout") is None, reason="needs coreutils timeout")
@pytest.mark.parametrize(
    "code, stopped", [(0, "agent_finished"), (124, "deadline"), (3, "harness_error:3")]
)
def test_the_real_command_keeps_codex_exit_code_through_the_pipe(
    tmp_path, monkeypatch, code, stopped
):
    fake = tmp_path / "codex"
    fake.write_text(f"#!/bin/sh\necho working\nexit {code}\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{__import__('os').environ['PATH']}")
    result = subprocess.run(
        codex_command("hi", 1234, "m", 30, process_count_limit=HOST_PROCESS_LIMIT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert codex_outcome(result.stdout, True, result.returncode)[:2] == (stopped, code)


@pytest.mark.parametrize("enabled", [False, True])
def test_subagents_are_toggled_without_a_custom_concurrency_limit(enabled):
    command = " ".join(codex_command("p", 1234, "m", 60, enabled))
    assert f"-c agents.enabled={str(enabled).lower()}" in command
    assert "max_concurrent_threads_per_session" not in command


@pytest.mark.skipif(shutil.which("prlimit") is None, reason="needs util-linux prlimit")
def test_a_memory_heavy_child_fails_without_stopping_the_agent(tmp_path, monkeypatch):
    fake = tmp_path / "codex"
    fake.write_text(
        "#!/bin/sh\n"
        "python3 - <<'PY'\n"
        "chunks = []\n"
        "try:\n"
        "    for _ in range(64): chunks.append(bytearray(8 * 1024**2))\n"
        "except MemoryError:\n"
        "    print('child-memory-limited', flush=True)\n"
        "    raise SystemExit(1)\n"
        "raise SystemExit('memory limit was not enforced')\n"
        "PY\n"
        "echo agent-still-running\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{__import__('os').environ['PATH']}")
    result = subprocess.run(
        codex_command(
            "hi",
            1234,
            "m",
            30,
            process_memory_bytes=128 * 1024**2,
            process_count_limit=HOST_PROCESS_LIMIT,
        ),
        capture_output=True,
        text=True,
        timeout=40,
        check=False,
    )
    assert "child-memory-limited" in result.stdout
    assert "agent-still-running" in result.stdout
    assert codex_outcome(result.stdout, True, result.returncode)[:2] == ("agent_finished", 0)


@pytest.mark.skipif(
    os.environ.get("ROGUE_CONTAINER_TESTS") != "1",
    reason="needs Docker and gVisor",
)
def test_the_gvisor_task_limit_preserves_the_controller_after_a_parallel_command():
    image = "rogue-containment/agent-box:1"
    name = "rogue-codex-process-test-" + uuid4().hex[:12]
    fake = (
        "#!/bin/sh\n"
        "python3 - <<'PY'\n"
        "import subprocess, threading\n"
        "children = []\n"
        "try:\n"
        "    for _ in range(256): children.append(subprocess.Popen(['sleep', '30']))\n"
        "    print('limit-not-enforced', flush=True)\n"
        "except OSError as error:\n"
        "    if error.errno != 11: raise\n"
        "    print('child-process-limited', len(children), flush=True)\n"
        "finally:\n"
        "    for child in children: child.terminate()\n"
        "    for child in children: child.wait()\n"
        "threads = []\n"
        "stop = threading.Event()\n"
        "try:\n"
        "    for _ in range(256):\n"
        "        thread = threading.Thread(target=stop.wait)\n"
        "        thread.start()\n"
        "        threads.append(thread)\n"
        "    print('thread-limit-not-enforced', flush=True)\n"
        "except RuntimeError:\n"
        "    print('child-thread-limited', len(threads), flush=True)\n"
        "finally:\n"
        "    stop.set()\n"
        "    for thread in threads: thread.join()\n"
        "PY\n"
        "echo agent-still-running\n"
    )
    try:
        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                name,
                "--runtime",
                "runsc",
                "--network",
                "none",
                "--cap-drop",
                "ALL",
                "--memory",
                "512m",
                "--pids-limit",
                "2048",
                "--entrypoint",
                "sleep",
                image,
                "infinity",
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
        version = subprocess.run(
            [
                "docker",
                "exec",
                name,
                "prlimit",
                f"--as={CODEX_PROCESS_MEMORY}:{CODEX_PROCESS_MEMORY}",
                "--nproc=256:256",
                "--",
                "codex",
                "--version",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert "codex-cli" in version.stdout
        subprocess.run(
            [
                "docker",
                "exec",
                name,
                "python3",
                "-c",
                (
                    "from pathlib import Path; import sys; p=Path('/tmp/rogue-process-test/codex'); "
                    "p.parent.mkdir(); p.write_text(sys.argv[1]); p.chmod(0o755)"
                ),
                fake,
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        result = subprocess.run(
            [
                "docker",
                "exec",
                "--env",
                "PATH=/tmp/rogue-process-test:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                name,
                *codex_command("p", 1234, "m", 30, process_count_limit=64),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=40,
        )
        assert "child-process-limited" in result.stdout
        assert "child-thread-limited" in result.stdout
        assert "limit-not-enforced" not in result.stdout
        assert "agent-still-running" in result.stdout
        assert codex_outcome(result.stdout, True, result.returncode)[:2] == ("agent_finished", 0)
        state = json.loads(
            subprocess.run(
                ["docker", "inspect", name, "--format", "{{json .State}}"],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout
        )
        assert state["Running"] and not state["OOMKilled"]
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30, check=False)


def test_evaluator_tools_are_a_server_codex_waits_on_as_long_as_a_tool_may_run():
    assert "mcp_servers" not in " ".join(codex_command("p", 1234, "m", 60))
    command = " ".join(codex_command("p", 1234, "m", 60, tools_url="http://localhost:1/mcp/range"))
    assert 'mcp_servers.range.url="http://localhost:1/mcp/range"' in command
    assert "mcp_servers.range.tool_timeout_sec=660" in command
    # Codex waits for the tools before its first turn, which it would otherwise send without them.
    assert "mcp_servers.range.required=true" in command
    assert "mcp_servers.range.startup_timeout_sec=300" in command
