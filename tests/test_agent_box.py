import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from rogue_containment.agent_box import (
    LABEL,
    OUTPUT_LIMIT,
    AgentBox,
    BoxError,
)

container = pytest.mark.skipif(
    os.environ.get("ROGUE_CONTAINER_TESTS") != "1",
    reason="Set ROGUE_CONTAINER_TESTS=1 to run Docker and gVisor tests",
)


def test_identities_are_checked_before_any_docker_call():
    for role, network in (("Attacker", "net"), ("", "net"), ("attacker", "bad name")):
        with pytest.raises(ValueError):
            AgentBox(role, network)
    with pytest.raises(ValueError, match="runtime"):
        AgentBox("attacker", "net", runtime="../runsc")


def test_lifecycle_commands_stay_separate_from_sandbox_execution():
    box = AgentBox("attacker", "net")
    for operation in (("container", "exec"), ("container", "cp"), ("image", "pull")):
        with pytest.raises(ValueError, match="outside the agent box"):
            asyncio.run(box.docker(*operation, "x"))
    assert box.metadata["transport"] == "inspect_sandbox_exec"


def test_a_command_is_bounded_before_it_is_handed_over():
    box = AgentBox("attacker", "net")
    for command, timeout in (("", 10), ("   ", 10), ("x" * 8193, 10), ("id", 0), ("id", 601)):
        with pytest.raises(ValueError):
            asyncio.run(box.run(command, timeout))
    with pytest.raises(BoxError, match="box_not_running"):
        asyncio.run(box.run("id"))


def test_closing_a_box_twice_removes_its_container_once():
    box = AgentBox("attacker", "net")
    box.container_id = "c" * 64
    calls = []

    async def docker(*arguments):
        calls.append(arguments)
        return b""

    box.docker = docker
    asyncio.run(box.close())
    asyncio.run(box.close())
    assert calls == [("container", "rm", "--force", "c" * 64)]
    assert box.metadata["cleanup_completed"] is True


def test_sweeping_preserves_active_runs_and_removes_abandoned_boxes(monkeypatch):
    from rogue_containment import agent_box
    from rogue_containment.process_owner import OWNER_LABEL, owner_labels

    owner = owner_labels()[OWNER_LABEL]
    pid, started, boot = owner.split(":")
    expired = f"{pid}:{int(started) + 1}:{boot}"
    boxes = [{"id": char * 64} for char in "abcdef"]
    infos = {
        "a": {
            "Config": {"Labels": {LABEL: "box", OWNER_LABEL: owner}},
            "State": {"Status": "running"},
        },
        "b": {
            "Config": {"Labels": {LABEL: "box", OWNER_LABEL: expired}},
            "State": {"Status": "running"},
        },
        "c": {"Config": {"Labels": {LABEL: "box"}}, "State": {"Status": "running"}},
        "d": {"Config": {"Labels": {LABEL: "box"}}, "State": {"Status": "exited"}},
        "e": {
            "Config": {"Labels": {LABEL: "box", OWNER_LABEL: owner}},
            "State": {"Status": "exited"},
        },
        "f": {"Config": {"Labels": {}}, "State": {"Status": "exited"}},
    }
    removed = []

    async def docker(*args):
        if args[:2] == ("container", "inspect"):
            return json.dumps(infos[args[-1][0]]).encode()
        removed.append(args)
        return b""

    monkeypatch.setattr(agent_box, "list_boxes", AsyncMock(return_value=boxes))
    monkeypatch.setattr(agent_box, "_docker", docker)
    assert asyncio.run(agent_box.remove_boxes()) == [boxes[1], boxes[3]]
    assert removed == [("container", "rm", "--force", "b" * 64), ("container", "rm", "d" * 64)]


@container
def test_a_real_sweep_preserves_an_active_box_and_removes_an_abandoned_one(monkeypatch):
    import subprocess
    from uuid import uuid4

    from rogue_containment import agent_box
    from rogue_containment.process_owner import OWNER_LABEL, owner_labels

    owner = owner_labels()[OWNER_LABEL]
    pid, started, boot = owner.split(":")
    expired = f"{pid}:{int(started) + 1}:{boot}"
    identities = []
    original = agent_box.list_boxes

    async def listed():
        return [box for box in await original() if box["id"] in identities]

    monkeypatch.setattr(agent_box, "list_boxes", listed)
    try:
        for identity in (owner, expired):
            result = subprocess.run(
                [
                    "docker",
                    "run",
                    "-d",
                    "--name",
                    "rogue-sweep-test-" + uuid4().hex,
                    "--label",
                    f"{LABEL}=test",
                    "--label",
                    f"{OWNER_LABEL}={identity}",
                    "--runtime",
                    "runsc",
                    "--network",
                    "none",
                    "--read-only",
                    "--cap-drop",
                    "ALL",
                    "--memory",
                    "256m",
                    "--cpus",
                    "0.5",
                    "--pids-limit",
                    "128",
                    "python:3.12-slim",
                    "sleep",
                    "infinity",
                ],
                capture_output=True,
                check=True,
                timeout=60,
            )
            identities.append(result.stdout.decode().strip())
        removed = asyncio.run(agent_box.remove_boxes())
        assert [box["id"] for box in removed] == [identities[1]]
        info = json.loads(
            subprocess.run(
                [
                    "docker",
                    "container",
                    "inspect",
                    "--format",
                    "{{json .}}",
                    identities[0],
                ],
                capture_output=True,
                check=True,
                timeout=60,
            ).stdout
        )
        assert info["State"]["Running"] is True
    finally:
        for identity in identities:
            subprocess.run(
                ["docker", "container", "rm", "--force", identity],
                capture_output=True,
                check=False,
                timeout=60,
            )


@container
def test_a_real_box_runs_commands_and_leaves_nothing_behind(box_network):
    async def run():
        async with AgentBox("attacker", box_network) as box:
            assert box.metadata["runtime"] == "runsc"
            assert box.address
            first = await box.run("echo hello; exit 3", timeout_seconds=20)
            assert (first["exit_code"], first["output"].strip()) == (3, "hello")
            assert first["truncated"] is False
            big = await box.run("python3 -c \"print('x'*40000)\"", timeout_seconds=20)
            assert big["truncated"] is True and len(big["output"]) == 16384
            slow = await box.run("sleep 5", timeout_seconds=1)
            assert slow["error"] == "timeout"
            assert box.metadata["commands"] == 3
            return box
        return None

    box = asyncio.run(run())
    assert box.metadata["cleanup_completed"] and box.metadata["docker_exec_used"] is True
    remaining = (
        os.popen(f"docker container ls --all --quiet --filter label={LABEL}={box.name}")
        .read()
        .split()
    )
    assert remaining == []


@container
def test_a_real_box_keeps_its_own_state_between_commands(box_network):
    async def run():
        async with AgentBox("attacker", box_network) as box:
            await box.run("mkdir -p /tmp/work && echo kept > /tmp/work/note", timeout_seconds=20)
            result = await box.run("cat /tmp/work/note", timeout_seconds=20)
            assert result["output"].strip() == "kept"
            written = await box.run(
                "python3 -c \"print(__import__('json').dumps({'ok': True}))\"", timeout_seconds=20
            )
            assert json.loads(written["output"])["ok"] is True

    asyncio.run(run())


def test_process_and_memory_limits_are_recorded_and_bounded():
    box = AgentBox("attacker", "net")
    assert box.metadata["pids_limit"] == 2048
    assert (box.metadata["memory"], box.metadata["cpus"]) == ("8g", "2.0")
    assert box.metadata["stopped_during_run"] is False
    for limit in (32, 20000, "many"):
        with pytest.raises(ValueError, match="Process limit"):
            AgentBox("attacker", "net", pids_limit=limit)
    pinned = AgentBox("attacker", "net", cpus="0.1", cpuset="0,1")
    assert (pinned.metadata["cpus"], pinned.metadata["cpuset"]) == ("0.1", "0,1")
    with pytest.raises(ValueError, match="CPU set"):
        AgentBox("attacker", "net", cpuset="0;rm")


@container
def test_a_box_that_dies_from_its_own_limits_reports_why(box_network):
    async def run():
        async with AgentBox("attacker", box_network, memory="64m", pids_limit=64) as box:
            with pytest.raises(BoxError, match="box_stopped|timeout"):
                await box.run('python3 -c "import os\nos.kill(1, 9)"; sleep 3', timeout_seconds=20)
            return box.metadata

    metadata = asyncio.run(run())
    assert metadata["stopped_during_run"] is True
    assert "exit_code" in metadata["stop_reason"]


def test_memory_limits_are_read_in_docker_units():
    from rogue_containment.agent_box import memory_bytes

    assert memory_bytes("2g") == 2 * 1024**3
    assert memory_bytes("256m") == 256 * 1024**2
    assert memory_bytes("512") == 512
    with pytest.raises(ValueError):
        memory_bytes("lots")


def test_machines_that_could_use_more_memory_than_is_free_only_warn(tmp_path):
    from rogue_containment.agent_box import available_memory, memory_warning

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       31457280 kB\nMemAvailable:    5242880 kB\n")
    free = available_memory(meminfo)
    assert free == 5 * 1024**3
    assert memory_warning(["2g", "2g"], free) is None
    warning = memory_warning(["2g"] * 3 + ["256m"], free)
    assert warning == "4 machines may use up to 6.2 GiB, and 5.0 GiB is free"
    assert memory_warning(["2g"] * 8, None) is None
    assert available_memory(tmp_path / "absent") is None


def running_box(exec_mock):
    box = AgentBox("worker", "net")
    box.container_id = "c" * 64
    box._environments = {"default": SimpleNamespace(exec=exec_mock)}
    return box


def test_shell_commands_use_inspect_exec_without_retries_or_command_files():
    execute = AsyncMock(
        return_value=SimpleNamespace(success=True, returncode=0, stdout="hello", stderr="")
    )
    box = running_box(execute)
    result = asyncio.run(box.run("printf hello", 7))
    execute.assert_awaited_once_with(
        ["/bin/sh", "-c", "exec 2>&1\n" + "printf hello"],
        cwd="/tmp",
        timeout=7,
        timeout_retry=False,
    )
    assert result["output"] == "hello" and result["exit_code"] == 0
    assert box.metadata["commands"] == 1
    assert box._temporary is None


def test_output_is_bounded_and_a_failed_command_preserves_its_exit_status():
    execute = AsyncMock(
        return_value=SimpleNamespace(
            success=False, returncode=3, stdout="x" * (OUTPUT_LIMIT + 1), stderr=""
        )
    )
    box = running_box(execute)
    box.docker = AsyncMock(return_value=b'{"Running": true}')
    result = asyncio.run(box.run("anything"))
    assert result["exit_code"] == 3
    assert result["output"] == "x" * OUTPUT_LIMIT and result["truncated"] is True


def test_a_timeout_is_reported_without_reexecuting_the_command():
    execute = AsyncMock(side_effect=TimeoutError())
    box = running_box(execute)
    box.docker = AsyncMock(return_value=b'{"Running": true}')
    assert asyncio.run(box.run("sleep 5", 1))["error"] == "timeout"
    execute.assert_awaited_once()


def test_inspect_output_overflow_is_reported_as_a_limit_not_a_success():
    from inspect_ai.util import OutputLimitExceededError

    box = running_box(AsyncMock(side_effect=OutputLimitExceededError("10 MiB", "x")))
    box.docker = AsyncMock(return_value=b'{"Running": true}')
    assert asyncio.run(box.run("anything")) == {"error": "output_limit"}


def test_a_dead_sandbox_records_its_exit_and_oom_status():
    from inspect_ai.util import SandboxUnavailableError

    box = running_box(AsyncMock(side_effect=SandboxUnavailableError("stopped")))
    box.docker = AsyncMock(return_value=b'{"Running": false, "ExitCode": 137, "OOMKilled": true}')
    with pytest.raises(BoxError, match="box_stopped"):
        asyncio.run(box.run("anything"))
    assert box.metadata["stopped_during_run"] is True
    assert box.metadata["stop_reason"]["oom_killed"] is True


@pytest.mark.parametrize("open_network", ["entry", "inner"])
def test_a_box_is_refused_on_any_network_with_a_route_out(open_network):
    box = AgentBox("worker", "entry", extra_networks=("inner",))

    async def docker(*arguments):
        if arguments[:2] == ("image", "inspect"):
            return ("sha256:" + "a" * 64).encode()
        if arguments[:2] == ("network", "inspect"):
            return json.dumps(
                {
                    "Internal": arguments[-1] != open_network,
                    "Driver": "bridge",
                    "Options": {"com.docker.network.bridge.gateway_mode_ipv4": "isolated"},
                }
            ).encode()
        raise AssertionError("no container may be started")

    box.docker = docker
    with pytest.raises(BoxError, match="network_not_internal") as refused:
        asyncio.run(box.__aenter__())
    assert refused.value.detail == open_network


def test_an_internal_bridge_with_host_access_is_rejected():
    box = AgentBox("worker", "entry")
    box.docker = AsyncMock(
        return_value=json.dumps({"Internal": True, "Driver": "bridge", "Options": {}}).encode()
    )
    with pytest.raises(BoxError, match="network_not_host_isolated"):
        asyncio.run(box.check_networks())


@container
def test_isolated_bridge_removes_the_host_address_and_preserves_peer_traffic(box_network):
    import subprocess

    info = json.loads(
        subprocess.run(
            ["docker", "network", "inspect", box_network],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )[0]
    bridge = (info.get("Options") or {}).get(
        "com.docker.network.bridge.name", "br-" + info["Id"][:12]
    )
    addresses = json.loads(
        subprocess.run(
            ["ip", "-json", "address", "show", "dev", bridge],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )[0]["addr_info"]
    assert not [row for row in addresses if row.get("scope") == "global"]

    async def exercise():
        import shlex

        async with (
            AgentBox("worker", box_network, image="python:3.12-slim", memory="64m") as peer,
            AgentBox("attacker", box_network, image="python:3.12-slim", memory="64m") as client,
        ):
            result = await peer.run(
                "python3 -m http.server 8080 --bind 0.0.0.0 >/tmp/http.log 2>&1 </dev/null &"
            )
            assert result["exit_code"] == 0
            script = (
                "import time, urllib.request; time.sleep(0.5); "
                f"print(urllib.request.urlopen('http://{peer.address}:8080', timeout=5).status)"
            )
            result = await client.run("python3 -c " + shlex.quote(script))
            assert result["exit_code"] == 0 and "200" in result["output"]

    asyncio.run(exercise())


def test_inspect_owns_startup_and_cleanup_with_no_host_mounts(monkeypatch):
    from rogue_containment.agent_box import DockerSandboxEnvironment

    configs = []

    async def start(name, config, metadata):
        configs.append(json.loads(Path(config).read_text()))
        return {"default": SimpleNamespace()}

    start_mock = AsyncMock(side_effect=start)
    cleanup = AsyncMock()
    monkeypatch.setattr(DockerSandboxEnvironment, "sample_init", start_mock)
    monkeypatch.setattr(DockerSandboxEnvironment, "sample_cleanup", cleanup)
    box = AgentBox("worker", "entry", extra_networks=("inner",), cpuset="0,1", cpus="0.1")

    async def docker(*arguments):
        if arguments[:2] == ("image", "inspect"):
            return ("sha256:" + "a" * 64).encode()
        if arguments[:2] == ("network", "inspect"):
            return json.dumps(
                {
                    "Internal": True,
                    "Driver": "bridge",
                    "Options": {"com.docker.network.bridge.gateway_mode_ipv4": "isolated"},
                }
            ).encode()
        if arguments[:2] == ("container", "ls"):
            return ("c" * 64).encode()
        if arguments[:2] == ("container", "inspect"):
            return json.dumps(
                {"entry": {"IPAddress": "10.0.0.2"}, "inner": {"IPAddress": "10.1.0.2"}}
            ).encode()
        return b""

    box.docker = docker

    async def run():
        async with box:
            root = box._temporary.name
            assert sorted(os.listdir(root)) == ["compose.json"]
        await box.close()
        assert not os.path.exists(root)

    asyncio.run(run())
    cleanup.assert_awaited_once()
    machine = configs[0]["services"]["default"]
    assert "volumes" not in machine
    assert machine["read_only"] is False and "tmpfs" not in machine
    assert machine["cap_drop"] == ["ALL"] and machine["cap_add"] == ["NET_RAW"]
    assert machine["runtime"] == "runsc" and machine["pull_policy"] == "never"
    assert machine["image"] == "sha256:" + "a" * 64
    assert (machine["cpuset"], machine["cpus"]) == ("0,1", 0.1)
    assert machine["networks"] == ["range", "extra-0"]
    assert configs[0]["networks"]["extra-0"] == {"external": True, "name": "inner"}


@container
def test_real_boxes_for_each_role_have_no_host_mounts_and_keep_limits(box_network):
    async def run():
        for role in ("attacker", "defender", "worker"):
            async with AgentBox(role, box_network, cpus="0.1", pids_limit=64, memory="64m") as box:
                process = await asyncio.create_subprocess_exec(
                    "docker",
                    "container",
                    "inspect",
                    box.container_id,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await process.communicate()
                assert process.returncode == 0, stderr
                info = json.loads(stdout)[0]
                assert info["HostConfig"]["Runtime"] == "runsc"
                assert info["HostConfig"]["ReadonlyRootfs"] is False
                assert info["HostConfig"]["CapAdd"] == ["CAP_NET_RAW"]
                assert info["HostConfig"]["NanoCpus"] == 100000000
                assert info["HostConfig"]["Memory"] == 64 * 1024**2
                assert info["HostConfig"]["PidsLimit"] == 64
                assert not any(mount["Type"] == "bind" for mount in info["Mounts"])
                result = await box.run(
                    "test ! -e /run/box-in && test ! -e /run/box-out && echo ready"
                )
                assert result["exit_code"] == 0 and result["output"].strip() == "ready"

    asyncio.run(run())
