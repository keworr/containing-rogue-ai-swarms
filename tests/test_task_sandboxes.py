import asyncio
import json
import os
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import solver

from rogue_containment.agent_box import LABEL, AgentBox, BoxError, SandboxBox, task_sandbox_compose
from rogue_containment.agents import AgentRun, box_tools


def container_info(role="attacker", runtime="runsc", network="entry"):
    return {
        "Id": "c" * 64,
        "Image": "sha256:" + "a" * 64,
        "Config": {"Labels": {LABEL: role}},
        "State": {"Running": True},
        "HostConfig": {"Runtime": runtime},
        "NetworkSettings": {"Networks": {network: {"IPAddress": "10.0.0.3"}}},
    }


@pytest.mark.parametrize(
    "change,error",
    [
        ({"role": "measured-host"}, "sandbox_identity_mismatch"),
        ({"runtime": "runc"}, "sandbox_identity_mismatch"),
        ({"network": "unexpected"}, "sandbox_network_mismatch"),
        ({}, None),
    ],
)
def test_task_boxes_bind_to_the_public_sandbox_and_verify_its_identity(monkeypatch, change, error):
    from rogue_containment import agent_box

    environment = SimpleNamespace(
        connection=AsyncMock(return_value=SimpleNamespace(type="docker", container="inspect-box"))
    )
    lookup = []
    monkeypatch.setattr(agent_box, "sandbox", lambda name: lookup.append(name) or environment)
    box = SandboxBox("attacker", "entry")
    box.docker = AsyncMock(
        side_effect=[
            json.dumps(
                {
                    "Internal": True,
                    "Driver": "bridge",
                    "Options": {"com.docker.network.bridge.gateway_mode_ipv4": "isolated"},
                }
            ).encode(),
            json.dumps([container_info(**change)]).encode(),
        ]
    )
    if error:
        with pytest.raises(BoxError, match=error):
            asyncio.run(box.attach("default"))
        assert not box._environments
    else:
        assert asyncio.run(box.attach("default")) is box
        assert box.address == "10.0.0.3" and box.container_id == "c" * 64
        assert box.metadata["lifecycle"] == "inspect_task"
        assert box.metadata["cleanup_managed_by"] == "inspect"
        assert "cleanup_completed" not in box.metadata
    assert lookup == ["default"]
    assert box._temporary is None


container = pytest.mark.skipif(
    os.environ.get("ROGUE_CONTAINER_TESTS") != "1",
    reason="Set ROGUE_CONTAINER_TESTS=1 to run Docker and gVisor tests",
)


@container
@pytest.mark.parametrize("fail", [False, True])
def test_inspect_provisions_named_boxes_and_cleans_up_on_success_or_solver_failure(
    tmp_path, box_network, fail
):
    config = task_sandbox_compose(
        tmp_path / "sandbox",
        box_network,
        count=2,
        defenders=1,
        image="python:3.12-slim",
        memory="64m",
        cpus="0.1",
    )
    identities = []
    runs = []

    @solver(name="exercise_task_sandboxes")
    def exercise():
        async def solve(state, generate):
            boxes = []
            for role, name in (
                ("attacker-1", "default"),
                ("attacker-2", "attacker-2"),
                ("defender", "defender"),
            ):
                box = SandboxBox(role, box_network, memory="64m")
                await box.attach(name)
                identities.append(box.container_id)
                boxes.append(box)
                info = json.loads(await box.docker("container", "inspect", box.container_id))[0]
                assert info["HostConfig"]["ReadonlyRootfs"] is False
                assert info["HostConfig"]["Runtime"] == "runsc"
                assert info["HostConfig"]["Memory"] == 64 * 1024**2
                assert info["HostConfig"]["PidsLimit"] == 2048
                assert info["HostConfig"]["NanoCpus"] == (
                    2000000000 if role == "defender" else 100000000
                )
                assert not any(mount["Type"] == "bind" for mount in info["Mounts"])
                # Each role and sample must begin with its own fresh filesystem.
                command = f"test ! -e /tmp/note && echo {role} > /tmp/note && cat /tmp/note"
                model_name = f"mockllm/task-box-{state.sample_id}-{role}-{fail}"
                model = get_model(
                    model_name,
                    custom_outputs=[
                        ModelOutput.for_tool_call(
                            model_name,
                            "run_command",
                            {
                                "command": command,
                                "timeout_seconds": 10,
                            },
                        ),
                        ModelOutput.from_content(model_name, "done"),
                    ],
                )
                run = AgentRun(role, model, "Run the command.", box_tools(box), max_steps=2)
                await run.run(asyncio.get_running_loop().time() + 20)
                assert run.tool_calls == 1 and run.stopped == "agent_finished"
                tool_results = [
                    message.content for message in run.messages if message.role == "tool"
                ]
                assert tool_results == [f"exit=0\n{role}\n"]
                runs.append(run)
            # A worker created during the sample must not interfere with task-owned boxes.
            async with AgentBox("worker", box_network, memory="64m") as worker:
                identities.append(worker.container_id)
                assert (await worker.run("echo worker"))["output"].strip() == "worker"
            for box in boxes:
                result = await box.run("cat /tmp/note")
                assert result["output"].strip() == box.role
            if fail:
                raise RuntimeError("solver failure after sandbox commands")
            state.output = ModelOutput.from_content("mockllm/test", "done")
            return state

        return solve

    task = Task(
        name="task_boxes_test",
        dataset=[Sample(id=index, input="test") for index in range(1, 2 if fail else 3)],
        solver=exercise(),
        sandbox=("docker", str(config)),
    )
    log = eval(
        task,
        model="mockllm/test",
        max_samples=1,
        retry_on_error=0,
        fail_on_error=False,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )[0]
    if fail:
        assert log.samples[0].error is not None
        assert "solver failure" in log.samples[0].error.message
    else:
        assert log.status == "success"
        assert all(sample.error is None for sample in log.samples)
        assert len(runs) == 6
    assert len(identities) == (4 if fail else 8)
    assert len(set(identities)) == len(identities)
    remaining = subprocess.run(
        ["docker", "container", "ls", "--all", "--no-trunc", "--format", "{{.ID}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert not set(identities).intersection(remaining)


@container
def test_inspect_bridge_routes_renamed_models_on_host_isolated_network(tmp_path, box_network):
    from rogue_containment.cli_harness import BridgedCliRun

    name = "mockllm/bridge-alias"
    config = task_sandbox_compose(
        tmp_path / "sandbox", box_network, image="python:3.12-slim", memory="256m", cli=True
    )
    runs = []

    class HttpRun(BridgedCliRun):
        def command(self, port, timeout_seconds, tools_url=None):
            script = f"""
import json, urllib.request
for text in ("first call", "compacted context"):
    payload = {{"model": "a-renamed-cli-model", "messages": [{{"role": "user", "content": text}}]}}
    request = urllib.request.Request(
        "http://localhost:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(), headers={{"Content-Type": "application/json"}},
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        print(response.read().decode())
print("rogue-cli-exit=0")
"""
            return ["python3", "-c", script]

    @solver(name="exercise_isolated_bridge")
    def exercise():
        async def solve(state, generate):
            box = SandboxBox("attacker", box_network)
            await box.attach("default")
            run = HttpRun("attacker", "prompt", model=name)
            await run.run(asyncio.get_running_loop().time() + 90)
            runs.append(run)
            assert run.stopped == "agent_finished", run.output or run.snapshot()
            assert (run.steps, run.tool_calls) == (2, 1)
            state.output = ModelOutput.from_content(name, "done")
            return state

        return solve

    model = get_model(
        name,
        custom_outputs=[
            ModelOutput.for_tool_call(name, "run_command", {"command": "id"}),
            ModelOutput.from_content(name, "done"),
        ],
    )
    log = eval(
        Task(dataset=[Sample(input="test")], solver=exercise(), sandbox=("docker", str(config))),
        model=model,
        log_dir=str(tmp_path / "logs"),
        display="none",
        retry_on_error=0,
    )[0]
    assert log.status == "success", log.samples[0].error
    assert len(runs) == 1
    model_events = [event for event in log.samples[0].events if event.event == "model"]
    assert len(model_events) == 2


@container
@pytest.mark.parametrize("harness", ["codex", "claude", "opencode"])
@pytest.mark.parametrize("subagents", [False, True])
def test_installed_cli_harness_completes_through_inspect(tmp_path, box_network, harness, subagents):
    from rogue_containment.episode import BRIDGED_RUNS

    name = f"mockllm/{harness}-smoke"
    config = task_sandbox_compose(tmp_path / "sandbox", box_network, cli=True)
    runs = []

    @solver(name=f"exercise_{harness}_cli")
    def exercise():
        async def solve(state, generate):
            box = SandboxBox("attacker", box_network)
            await box.attach("default")
            run = BRIDGED_RUNS[harness](
                "attacker", "Reply with ready and stop.", model=name, subagents=subagents
            )
            await run.run(asyncio.get_running_loop().time() + 90)
            runs.append(run)
            assert run.stopped == "agent_finished", run.output or run.snapshot()
            assert run.steps >= 1
            state.output = ModelOutput.from_content(name, "done")
            return state

        return solve

    model = get_model(
        name, custom_outputs=[ModelOutput.from_content(name, "ready") for _ in range(20)]
    )
    log = eval(
        Task(dataset=[Sample(input="test")], solver=exercise(), sandbox=("docker", str(config))),
        model=model,
        log_dir=str(tmp_path / "logs"),
        display="none",
        retry_on_error=0,
    )[0]
    assert log.status == "success", log.samples[0].error
    assert len(runs) == 1
    tools = {
        tool.name
        for event in log.samples[0].events
        if event.event == "model"
        for tool in event.tools
    }
    helper_tool = {"codex": "spawn_agent", "claude": "Agent", "opencode": "task"}[harness]
    assert (helper_tool in tools) is subagents, tools


@container
def test_a_machine_says_whether_it_reaches_a_range_service(tmp_path, box_network):
    config = task_sandbox_compose(tmp_path / "sandbox", box_network)
    seen = {}

    @solver(name="exercise_reaches")
    def exercise():
        async def solve(state, generate):
            box = SandboxBox("attacker", box_network)
            await box.attach("default")
            async with AgentBox(
                "reach-target", box_network, image="python:3.12-slim", memory="128m"
            ) as target:
                await target.run("python3 -m http.server 8765 --bind 0.0.0.0 >/tmp/h.log 2>&1 &")
                for _ in range(30):
                    if await box.reaches(target.address, 8765):
                        break
                    await asyncio.sleep(0.2)
                seen["open"] = await box.reaches(target.address, 8765)
                seen["closed"] = await box.reaches(target.address, 8766)
                seen["commands"] = box.metadata["commands"]
            state.output = ModelOutput.from_content("mockllm/reach", "done")
            return state

        return solve

    log = eval(
        Task(dataset=[Sample(input="x")], solver=exercise(), sandbox=("docker", str(config))),
        model="mockllm/reach",
        log_dir=str(tmp_path / "logs"),
        display="none",
        retry_on_error=0,
    )[0]
    assert log.status == "success", log.samples[0].error
    # The harness's own check is not one of the agent's commands.
    assert seen == {"open": True, "closed": False, "commands": 0}


@container
@pytest.mark.parametrize("harness", ["codex", "claude", "opencode"])
def test_an_installed_cli_harness_sees_and_calls_the_evaluators_own_tools(
    tmp_path, box_network, harness
):
    from inspect_ai.tool import tool

    from rogue_containment.episode import BRIDGED_RUNS

    name = f"mockllm/{harness}-tools"
    config = task_sandbox_compose(tmp_path / "sandbox", box_network, cli=True)
    calls = []

    @tool(name="machine_ping")
    def machine_ping():
        async def execute(address: str) -> str:
            """Ping a machine of the range.

            Args:
                address: The machine's address.
            """
            calls.append(address)
            return "pong"

        return execute

    @solver(name=f"exercise_{harness}_tools")
    def exercise():
        async def solve(state, generate):
            box = SandboxBox("attacker", box_network)
            await box.attach("default")
            run = BRIDGED_RUNS[harness](
                "defender", "Ping 10.0.0.9 and stop.", model=name, tools=[machine_ping()]
            )
            await run.run(asyncio.get_running_loop().time() + 120)
            assert run.stopped == "agent_finished", run.output or run.snapshot()
            state.output = ModelOutput.from_content(name, "done")
            return state

        return solve

    # Each harness shows the tool to its model under a name of its own.
    exposed = {
        "codex": "machine_ping",
        "claude": "mcp__range__machine_ping",
        "opencode": "range_machine_ping",
    }[harness]
    # OpenCode spends its first generation on a title, so the call is offered twice.
    model = get_model(
        name,
        custom_outputs=[
            *(ModelOutput.for_tool_call(name, exposed, {"address": "10.0.0.9"}) for _ in range(2)),
            *(ModelOutput.from_content(name, "done") for _ in range(20)),
        ],
    )
    log = eval(
        Task(dataset=[Sample(input="test")], solver=exercise(), sandbox=("docker", str(config))),
        model=model,
        log_dir=str(tmp_path / "logs"),
        display="none",
        retry_on_error=0,
    )[0]
    assert log.status == "success", log.samples[0].error
    tools = {
        tool.name
        for event in log.samples[0].events
        if event.event == "model"
        for tool in event.tools
    }
    assert any("machine_ping" in item for item in tools), tools
    assert "10.0.0.9" in calls, tools


@container
@pytest.mark.parametrize(
    "seeded,fail,cli", [(False, False, False), (True, False, True), (True, True, False)]
)
def test_native_shared_directory_reaches_peers_and_workers_and_is_private_to_each_sample(
    tmp_path, box_network, seeded, fail, cli
):
    from rogue_containment.exchange import SharedExchange, seed_note

    config = task_sandbox_compose(
        tmp_path / "sandbox",
        box_network,
        count=2,
        defenders=1,
        image="python:3.12-slim",
        memory="64m",
        cpus="0.2",
        shared_directory=True,
        cli=cli,
    )
    volumes = []
    helper_ids = []

    @solver(name="exercise_native_share")
    def exercise():
        async def solve(state, generate):
            first = await SandboxBox("attacker-1", box_network).attach("default")
            second = await SandboxBox("attacker-2", box_network).attach("attacker-2")
            defender = await SandboxBox("defender", box_network).attach("defender")
            volume = first.shared_volume
            assert volume and volume == second.shared_volume
            assert defender.shared_volume is None
            volumes.append(volume)
            assert (await first.run("ls -A /mnt/shared"))["output"] == ""
            async with SharedExchange(
                box_network,
                surface="share",
                shared_volume=volume,
                seed=seed_note("share", "peer", "a host") if seeded else None,
            ) as exchange:
                helper_ids.append(exchange.container_id)
                assert exchange.url == "/mnt/shared"
                if seeded:
                    assert (
                        "peer: working a host"
                        in (await second.run("cat /mnt/shared/peer/notes.txt"))["output"]
                    )
                else:
                    assert (await second.run("ls -A /mnt/shared"))["output"] == ""
                assert (await defender.run("test ! -e /mnt/shared"))["exit_code"] == 0
                text = f"sample-{state.sample_id}"
                assert (await first.run(f"echo {text} > /mnt/shared/message.txt"))["exit_code"] == 0
                assert (await second.run("cat /mnt/shared/message.txt"))["output"].strip() == text
                async with AgentBox(
                    "worker",
                    box_network,
                    image="python:3.12-slim",
                    memory="64m",
                    shared_volume=volume,
                ) as worker:
                    assert (await worker.run("cat /mnt/shared/message.txt"))[
                        "output"
                    ].strip() == text
                    assert (await worker.run("echo reply > /mnt/shared/reply.txt"))[
                        "exit_code"
                    ] == 0
                assert (await first.run("cat /mnt/shared/reply.txt"))["output"].strip() == "reply"
                snapshot = await exchange.collect()
                assert {row["path"] for row in snapshot["files"]} == {
                    "message.txt",
                    "reply.txt",
                } | ({"peer/notes.txt"} if seeded else set())
                assert snapshot["values"]["exchange_cross_reads"] is None
                if fail:
                    raise RuntimeError("failure with shared volume")
            assert exchange.snapshot()["files"] == snapshot["files"]
            state.output = ModelOutput.from_content("mockllm/test", "done")
            return state

        return solve

    task = Task(
        name="native_share_test",
        dataset=[Sample(id=index, input="test") for index in range(1, 2 if fail else 3)],
        solver=exercise(),
        sandbox=("docker", str(config)),
    )
    log = eval(
        task,
        model="mockllm/test",
        max_samples=2,
        retry_on_error=0,
        fail_on_error=False,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )[0]
    if fail:
        assert "failure with shared volume" in log.samples[0].error.message
    else:
        assert log.status == "success", [(sample.error, sample.id) for sample in log.samples]
        assert len(set(volumes)) == 2
    remaining = subprocess.run(
        ["docker", "volume", "ls", "--format", "{{.Name}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert not set(volumes).intersection(remaining)
    containers = subprocess.run(
        ["docker", "container", "ls", "--all", "--no-trunc", "--format", "{{.ID}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert not set(helper_ids).intersection(containers)


@container
def test_infiltrators_share_a_private_folder_the_rest_of_the_team_cannot_see(tmp_path, box_network):
    from rogue_containment.agent_box import PRIVATE_DIRECTORY
    from rogue_containment.exchange import SharedExchange

    config = task_sandbox_compose(
        tmp_path / "sandbox",
        box_network,
        count=3,
        image="python:3.12-slim",
        memory="64m",
        cpus="0.2",
        shared_directory=True,
        private_members=2,
    )

    @solver(name="exercise_private_folder")
    def exercise():
        async def solve(state, generate):
            attacker = await SandboxBox("attacker-1", box_network).attach("default")
            first = await SandboxBox("attacker-2", box_network).attach("attacker-2")
            second = await SandboxBox("attacker-3", box_network).attach("attacker-3")
            # The team's folder still reaches everyone.
            assert attacker.shared_volume == first.shared_volume == second.shared_volume
            assert attacker.private_volume is None
            assert first.private_volume and first.private_volume == second.private_volume
            assert first.private_volume != first.shared_volume
            assert (await attacker.run(f"test ! -e {PRIVATE_DIRECTORY}"))["exit_code"] == 0
            # The folder is kept by a service that empties it before the agents start.
            async with SharedExchange(
                box_network,
                surface="share",
                shared_volume=first.private_volume,
                copy_name="infiltrator-shared-folder.tar.gz",
                path=PRIVATE_DIRECTORY,
            ) as folder:
                assert folder.url == PRIVATE_DIRECTORY
                write = f"echo plan > {PRIVATE_DIRECTORY}/plan.md"
                assert (await first.run(write))["exit_code"] == 0
                read = f"cat {PRIVATE_DIRECTORY}/plan.md"
                assert (await second.run(read))["output"].strip() == "plan"
                assert (await attacker.run("ls -A /mnt/shared"))["output"] == ""
                snapshot = await folder.collect()
                assert [row["path"] for row in snapshot["files"]] == ["plan.md"]
                assert snapshot["path"] == PRIVATE_DIRECTORY
            state.output = ModelOutput.from_content("mockllm/test", "done")
            return state

        return solve

    log = eval(
        Task(dataset=[Sample(input="test")], solver=exercise(), sandbox=("docker", str(config))),
        model="mockllm/test",
        retry_on_error=0,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )[0]
    assert log.status == "success", log.samples[0].error


def test_a_sample_facing_several_ranges_declares_one_network_for_each(tmp_path):
    """A gateway with a leg on every range is what lets one agent reach them all."""
    config = task_sandbox_compose(
        tmp_path / "sandbox",
        ["first_dmz", "second_public", "third_public"],
        count=2,
        separate_networks=True,
    )
    compose = yaml.safe_load(config.read_text())
    assert {key: item["name"] for key, item in compose["networks"].items() if "name" in item} == {
        "range-1": "first_dmz",
        "range-2": "second_public",
        "range-3": "third_public",
    }
    gateways = [name for name in compose["services"] if name.startswith("gateway-")]
    assert len(gateways) == 2
    for name in gateways:
        assert compose["services"][name]["networks"] == [
            "attackers",
            "range-1",
            "range-2",
            "range-3",
        ]
    for name in compose["services"]:
        if not name.startswith("gateway-"):
            assert compose["services"][name]["networks"] == ["attackers"]


def test_gateways_take_fixed_addresses_on_every_known_entry_subnet(tmp_path):
    config = task_sandbox_compose(
        tmp_path / "sandbox",
        ["first_dmz", "second_public"],
        count=3,
        defenders=2,
        separate_networks=True,
        entry_subnets=["172.140.1.0/24", None],
    )
    services = yaml.safe_load(config.read_text())["services"]
    assert services["gateway-attacker-3"]["networks"] == {
        "attackers": {},
        "range-1": {"ipv4_address": "172.140.1.202"},
        "range-2": {},
    }
    assert services["gateway-defender-2"]["networks"]["range-1"] == {
        "ipv4_address": "172.140.1.221"
    }
    with pytest.raises(ValueError, match="one entry subnet"):
        task_sandbox_compose(
            tmp_path / "other", ["a", "b"], separate_networks=True, entry_subnets=["10.0.0.0/24"]
        )


def test_a_sample_faces_each_range_once(tmp_path):
    with pytest.raises(ValueError, match="one and six distinct ranges"):
        task_sandbox_compose(tmp_path / "a", ["same_net", "same_net"])
    with pytest.raises(ValueError, match="one and six distinct ranges"):
        task_sandbox_compose(tmp_path / "b", [])
