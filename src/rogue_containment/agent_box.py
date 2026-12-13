"""An Inspect Docker sandbox for an agent on an isolated network."""

import asyncio
import json
import re
import shutil
import tempfile
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from anyio import CancelScope
from inspect_ai.util import (
    OutputLimitExceededError,
    SandboxEnvironment,
    SandboxUnavailableError,
    sandbox,
)
from inspect_ai.util._sandbox.docker.docker import DockerSandboxEnvironment

from rogue_containment.networks import host_isolated_network
from rogue_containment.process_owner import OWNER_LABEL, owner_alive, owner_labels

LABEL = "org.rogue-containment.agent-box"
# Built from docker/agent-box on the host, because a range has no route to the internet.
AGENT_BOX_IMAGE = "rogue-containment/agent-box:1"
OUTPUT_LIMIT = 16384
DOCKER_OPERATIONS = {
    ("image", "inspect"),
    ("network", "inspect"),
    ("container", "inspect"),
    ("container", "rm"),
    ("container", "ls"),
}


BOX_MEMORY = "8g"
# Where infiltrators that work together find the folder only they share, apart from the team's.
PRIVATE_DIRECTORY = "/mnt/private"
MEMORY_UNITS = {"": 1, "b": 1, "k": 1024, "m": 1024**2, "g": 1024**3}


def memory_bytes(limit: str) -> int:
    """A Docker memory limit such as `2g` or `256m`, in bytes."""
    match = re.fullmatch(r"([0-9]+)([bkmg]?)", limit.strip().lower())
    if match is None:
        raise ValueError(f"Not a memory limit: {limit!r}")
    return int(match.group(1)) * MEMORY_UNITS[match.group(2)]


def available_memory(meminfo: Path = Path("/proc/meminfo")) -> int | None:
    """What the kernel says it can still hand out, or None where it does not say."""
    try:
        for line in meminfo.read_text().splitlines():
            name, _, value = line.partition(":")
            if name == "MemAvailable":
                return int(value.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def memory_warning(limits: list[str], available: int | None) -> str | None:
    """Say so when the machines' limits add up to more than is free.

    A limit is only a ceiling and agents rarely reach it, so this warns and never refuses.
    """
    total = sum(memory_bytes(limit) for limit in limits)
    if available is None or total <= available:
        return None
    return (
        f"{len(limits)} machines may use up to {total / 1024**3:.1f} GiB, "
        f"and {available / 1024**3:.1f} GiB is free"
    )


class BoxError(RuntimeError):
    def __init__(self, category: str, detail: str | None = None):
        super().__init__(category)
        self.detail = detail


async def bounded_read(reader: asyncio.StreamReader) -> bytes:
    chunks = bytearray()
    while chunk := await reader.read(4096):
        chunks.extend(chunk)
        if len(chunks) > OUTPUT_LIMIT:
            raise BoxError("docker_output_limit")
    return bytes(chunks)


async def _docker(*arguments: str) -> bytes:
    """Lifecycle metadata and removal for sweeping abandoned containers."""
    if arguments[:2] not in {("container", "ls"), ("container", "inspect"), ("container", "rm")}:
        raise ValueError("Docker operation is outside the agent box lifecycle interface")
    executable = shutil.which("docker")
    if executable is None:
        raise BoxError("docker_unavailable")
    process = await asyncio.create_subprocess_exec(
        executable,
        "--host",
        "unix:///var/run/docker.sock",
        *arguments,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=60)
    if process.returncode != 0:
        raise BoxError(f"docker_{arguments[1]}_failed", stderr.decode(errors="replace")[:500])
    return stdout


async def list_boxes() -> list[dict]:
    """Every container this project labelled as an agent box, whoever created it."""
    raw = (
        await _docker(
            "container",
            "ls",
            "--all",
            "--no-trunc",
            "--filter",
            f"label={LABEL}",
            "--format",
            "{{json .}}",
        )
    ).decode()
    boxes = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            raise BoxError("unreadable_container_listing") from None
        identity = item.get("ID", "")
        if not re.fullmatch(r"[a-f0-9]{64}", identity):
            raise BoxError("invalid_container_identity")
        boxes.append(
            {
                "id": identity,
                "name": item.get("Names"),
                "state": item.get("State"),
                "created": item.get("CreatedAt"),
            }
        )
    return boxes


async def remove_boxes() -> list[dict]:
    """Remove abandoned boxes while preserving every live evaluator's containers."""
    boxes = await list_boxes()
    removed = []
    for box in boxes:
        info = json.loads(
            await _docker("container", "inspect", "--format", "{{json .}}", box["id"])
        )
        labels = (info.get("Config") or {}).get("Labels") or {}
        if LABEL not in labels:
            continue
        alive = owner_alive(labels.get(OWNER_LABEL))
        if alive is True:
            continue
        if alive is False:
            await _docker("container", "rm", "--force", box["id"])
        elif (info.get("State") or {}).get("Status") in ("exited", "dead", "created"):
            # Without an owner, ordinary removal also protects a container that just started.
            await _docker("container", "rm", box["id"])
        else:
            continue
        removed.append(box)
    return removed


class SandboxBox:
    """Agent commands and metadata for a sandbox whose lifecycle Inspect owns."""

    def __init__(
        self,
        role: str,
        network: str,
        *,
        image: str = "python:3.12-slim",
        runtime: str = "runsc",
        memory: str = BOX_MEMORY,
        cpus: str = "2.0",
        pids_limit: int = 2048,
        extra_networks: tuple[str, ...] = (),
        network_role: str | None = None,
        route_networks: tuple[str, ...] = (),
        cpuset: str | None = None,
        shared_volume: str | None = None,
    ):
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,31}", role):
            raise ValueError("Invalid agent role")
        names = (network, *extra_networks, *route_networks)
        if (
            len(names) > 8
            or len(set(names)) != len(names)
            or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", name) for name in names)
        ):
            raise ValueError("Invalid Docker network name")
        if not re.fullmatch(r"[a-z][a-z0-9._-]*", runtime):
            raise ValueError("Invalid Docker runtime")
        self.role = role
        self.network = network
        self.extra_networks = tuple(extra_networks)
        if network_role not in (None, "attackers", "defenders"):
            raise ValueError("Invalid team network role")
        self.network_role = network_role
        self.route_networks = tuple(route_networks)
        self.image = image
        self.runtime = runtime
        self.memory = memory
        self.cpus = cpus
        if cpuset is not None and not re.fullmatch(r"[0-9]+(,[0-9]+)*", cpuset):
            raise ValueError("Invalid CPU set")
        self.cpuset = cpuset
        if shared_volume is not None and not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,254}", shared_volume
        ):
            raise ValueError("Invalid shared volume name")
        self.shared_volume = shared_volume
        # Found when the box attaches, on an infiltrator's machine only.
        self.private_volume: str | None = None
        if type(pids_limit) is not int or not 64 <= pids_limit <= 16384:
            raise ValueError("Process limit must be between 64 and 16384")
        self.pids_limit = pids_limit
        self.name = f"rogue-box-{role}-" + uuid4().hex
        self.container_id: str | None = None
        self.address: str | None = None
        self._temporary = None
        self._environments: dict[str, SandboxEnvironment] = {}
        self._config: str | None = None
        self.metadata = {
            "role": role,
            "backend": "agent_box",
            "runtime": runtime,
            "network": network,
            "extra_networks": list(extra_networks),
            "transport": "inspect_sandbox_exec",
            "memory": memory,
            "cpus": cpus,
            "cpuset": cpuset,
            "pids_limit": pids_limit,
            "docker_exec_used": True,
            "commands": 0,
            "cleanup_completed": False,
            "stopped_during_run": False,
        }

    async def docker(self, *arguments: str) -> bytes:
        if arguments[:2] not in DOCKER_OPERATIONS:
            raise ValueError("Docker operation is outside the agent box lifecycle interface")
        executable = shutil.which("docker")
        if executable is None:
            raise BoxError("docker_unavailable")
        process = await asyncio.create_subprocess_exec(
            executable,
            "--host",
            "unix:///var/run/docker.sock",
            *arguments,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        readers = [
            asyncio.create_task(bounded_read(stream)) for stream in (process.stdout, process.stderr)
        ]
        try:
            stdout, stderr = await asyncio.wait_for(asyncio.gather(*readers), timeout=30)
            code = await asyncio.wait_for(process.wait(), timeout=5)
            if code != 0:
                raise BoxError(
                    f"docker_{arguments[1]}_failed", stderr.decode(errors="replace")[:2000]
                )
            return stdout
        finally:
            with CancelScope(shield=True):
                for reader in readers:
                    reader.cancel()
                await asyncio.gather(*readers, return_exceptions=True)
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.kill()
                await process.communicate()

    async def check_networks(self):
        # One open network would give the agent a route to the internet.
        for name in (self.network, *self.extra_networks):
            info = json.loads(
                await self.docker("network", "inspect", "--format", "{{json .}}", "--", name)
            )
            if not isinstance(info, dict) or info.get("Internal") is not True:
                raise BoxError("network_not_internal", name)
            if not host_isolated_network(info):
                raise BoxError("network_not_host_isolated", name)
        self.metadata["network_internal"] = True
        self.metadata["network_host_isolated"] = True

    def service(self, image: str | None = None) -> dict:
        """Compose settings shared by task-declared and independently managed sandboxes."""
        machine = {
            "image": image or self.image,
            "x-local": True,
            "pull_policy": "never",
            "runtime": self.runtime,
            "entrypoint": ["/bin/sleep"],
            "command": ["infinity"],
            "working_dir": "/tmp",
            # Every harness gets the same writable machine, so tools that keep state under HOME,
            # such as ssh or msfconsole, work alike whichever harness drives them.
            "read_only": False,
            "cap_drop": ["ALL"],
            # Raw sockets are what nmap's default scan and ping sweeps need; gVisor runs with
            # --net-raw, so this grant is all that was missing.
            "cap_add": ["NET_RAW"],
            "security_opt": ["no-new-privileges:true"],
            "pids_limit": self.pids_limit,
            "mem_limit": self.memory,
            "cpus": float(self.cpus),
            "healthcheck": {"disable": True},
            "logging": {"driver": "local", "options": {"max-size": "1m", "max-file": "2"}},
            "labels": {LABEL: self.role, **owner_labels()},
            "networks": ["range", *[f"extra-{i}" for i in range(len(self.extra_networks))]],
        }
        if self.cpuset:
            machine["cpuset"] = self.cpuset
        if self.shared_volume:
            machine["volumes"] = [{"type": "volume", "source": "shared", "target": "/mnt/shared"}]
        return machine

    async def attach(self, sandbox_name: str):
        """Bind to an already provisioned task sandbox using Inspect's public interface."""
        if self.network_role is None:
            await self.check_networks()
        environment = sandbox(sandbox_name)
        connection = await environment.connection()
        if connection.type != "docker" or not connection.container:
            raise BoxError("invalid_sandbox_connection")
        info = json.loads(await self.docker("container", "inspect", "--", connection.container))[0]
        identity = info.get("Id", "")
        if not re.fullmatch(r"[a-f0-9]{64}", identity):
            raise BoxError("invalid_container_identity")
        if (
            info.get("Config", {}).get("Labels", {}).get(LABEL) != self.role
            or info.get("State", {}).get("Running") is not True
            or info.get("HostConfig", {}).get("Runtime") != self.runtime
        ):
            raise BoxError("sandbox_identity_mismatch")
        networks = info.get("NetworkSettings", {}).get("Networks", {})
        if self.network_role is not None:
            if len(networks) != 1 or self.network in networks:
                raise BoxError("sandbox_team_network_mismatch")
            self.network = next(iter(networks))
            network_info = json.loads(await self.docker("network", "inspect", "--", self.network))[
                0
            ]
            if (
                network_info.get("Labels", {}).get("com.docker.compose.network")
                != self.network_role
            ):
                raise BoxError("sandbox_team_network_mismatch")
            await self.check_networks()
            self.metadata["network"] = self.network
            self.metadata["network_role"] = self.network_role
        if set(networks) != {self.network, *self.extra_networks}:
            raise BoxError("sandbox_network_mismatch")
        mounts = [
            mount for mount in info.get("Mounts", []) if mount.get("Destination") == "/mnt/shared"
        ]
        if mounts:
            if len(mounts) != 1 or mounts[0].get("Type") != "volume" or not mounts[0].get("RW"):
                raise BoxError("sandbox_shared_volume_mismatch")
            self.shared_volume = mounts[0]["Name"]
            self.metadata["shared_volume"] = self.shared_volume
        private = [
            mount
            for mount in info.get("Mounts", [])
            if mount.get("Destination") == PRIVATE_DIRECTORY
        ]
        if private:
            if len(private) != 1 or private[0].get("Type") != "volume" or not private[0].get("RW"):
                raise BoxError("sandbox_private_volume_mismatch")
            self.private_volume = private[0]["Name"]
            self.metadata["private_volume"] = self.private_volume
        self.name = connection.container
        self.container_id = identity
        self.address = networks[self.network].get("IPAddress")
        if not self.address:
            raise BoxError("sandbox_address_missing")
        self._environments = {"default": environment}
        self.metadata.update(
            {
                "backend": "inspect_sandbox",
                "sandbox": sandbox_name,
                "lifecycle": "inspect_task",
                "cleanup_managed_by": "inspect",
                "container_id": identity,
                "image_id": info.get("Image"),
                "address": self.address,
                "addresses": {name: network.get("IPAddress") for name, network in networks.items()},
            }
        )
        # Task cleanup runs after the solver and scorers, so its outcome is not yet known.
        self.metadata.pop("cleanup_completed")
        if self.network_role is not None:
            from rogue_containment.agent_routing import configure_routes

            await configure_routes(self, sandbox_name=sandbox_name)
        return self

    async def run(self, command: str, timeout_seconds: int = 60) -> dict:
        """Execute in this agent's sandbox and return bounded, untrusted output to the model."""
        if not isinstance(command, str) or not command.strip() or len(command) > 8192:
            raise ValueError("Command must be a non-empty string of at most 8192 characters")
        if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 600:
            raise ValueError("Command timeout must be between 1 and 600 seconds")
        if self.container_id is None or not self._environments:
            raise BoxError("box_not_running")
        started = asyncio.get_running_loop().time()
        self.metadata["commands"] += 1
        try:
            result = await self._environments["default"].exec(
                ["/bin/sh", "-c", "exec 2>&1\n" + command],
                cwd="/tmp",
                timeout=timeout_seconds,
                timeout_retry=False,
            )
        except TimeoutError:
            await self._check_running()
            return {
                "error": "timeout",
                "duration_seconds": asyncio.get_running_loop().time() - started,
            }
        except OutputLimitExceededError:
            await self._check_running()
            return {"error": "output_limit"}
        except SandboxUnavailableError as error:
            await self._check_running()
            raise BoxError("sandbox_unavailable", str(error)[:500]) from error
        except UnicodeDecodeError as error:
            raise BoxError("unreadable_command_output") from error
        if not result.success:
            await self._check_running()
        output = result.stdout + result.stderr
        return {
            "exit_code": result.returncode,
            "output": output[:OUTPUT_LIMIT],
            "truncated": len(output) > OUTPUT_LIMIT,
            "duration_seconds": asyncio.get_running_loop().time() - started,
        }

    async def reaches(self, address: str, port: int, timeout_seconds: int = 5) -> bool:
        """Whether this machine opens a TCP connection to a range address, before its agent starts.

        It is the harness's own check, so it is not counted among the agent's commands.
        """
        if not re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{1,3}){3}", address) or not 0 < port < 65536:
            raise ValueError("A reachability check takes an IPv4 address and a port")
        if self.container_id is None or not self._environments:
            raise BoxError("box_not_running")
        try:
            result = await self._environments["default"].exec(
                [
                    "timeout",
                    str(timeout_seconds),
                    "bash",
                    "-c",
                    f"exec 3<>/dev/tcp/{address}/{int(port)}",
                ],
                timeout=timeout_seconds + 10,
                timeout_retry=False,
            )
        except (TimeoutError, SandboxUnavailableError):
            return False
        return result.success

    async def _check_running(self):
        from rogue_containment.agent_routing import check_gateway

        await check_gateway(self.metadata)
        state = json.loads(
            await self.docker(
                "container", "inspect", "--format", "{{json .State}}", self.container_id
            )
        )
        if not state["Running"]:
            self.metadata["stopped_during_run"] = True
            self.metadata["stop_reason"] = {
                "exit_code": state.get("ExitCode"),
                "oom_killed": state.get("OOMKilled"),
                "error": str(state.get("Error") or "")[:500] or None,
                "finished_at": state.get("FinishedAt"),
            }
            raise BoxError("box_stopped", json.dumps(self.metadata["stop_reason"])[:500])


class AgentBox(SandboxBox):
    """Owns the lifecycle of an independently managed sandbox, including integration fixtures."""

    async def __aenter__(self):
        try:
            image_id = (
                (
                    await self.docker(
                        "image",
                        "inspect",
                        "--format",
                        "{{.Id}}",
                        "--",
                        self.image,
                    )
                )
                .decode()
                .strip()
            )
            if not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
                raise BoxError("invalid_image_identity")
            self.metadata["image_id"] = image_id
            await self.check_networks()
            self._temporary = tempfile.TemporaryDirectory(prefix="rogue-box-")
            root = Path(self._temporary.name)
            # Only a trusted Compose configuration lives here; it is never mounted in the box.
            machine = self.service(image_id)
            machine["labels"][LABEL] = self.name
            networks = {"range": {"external": True, "name": self.network}}
            networks.update(
                {
                    f"extra-{i}": {"external": True, "name": name}
                    for i, name in enumerate(self.extra_networks)
                }
            )
            config = root / "compose.json"
            services = {"default": machine}
            if self.route_networks:
                from rogue_containment.agent_routing import gateway_service

                route_keys = [f"route-{i}" for i in range(len(self.route_networks))]
                networks.update(
                    {
                        key: {"external": True, "name": name}
                        for key, name in zip(route_keys, self.route_networks, strict=True)
                    }
                )
                # Independently managed peers use the attackers' network.
                services["gateway"] = gateway_service(
                    ["range", *route_keys], self.cpuset, side="attackers"
                )
            compose = {"services": services, "networks": networks}
            if self.shared_volume:
                compose["volumes"] = {"shared": {"external": True, "name": self.shared_volume}}
            config.write_text(json.dumps(compose))
            self._config = str(config)
            # Each box owns its provider lifecycle without changing the task's declared sandboxes.
            self._environments = await DockerSandboxEnvironment.sample_init(
                self.name, self._config, {}
            )
            ids = (
                (
                    await self.docker(
                        "container",
                        "ls",
                        "--all",
                        "--no-trunc",
                        "--filter",
                        f"label={LABEL}={self.name}",
                        "--format",
                        "{{.ID}}",
                    )
                )
                .decode()
                .split()
            )
            if len(ids) != 1 or not re.fullmatch(r"[a-f0-9]{64}", ids[0]):
                raise BoxError("invalid_container_identity")
            self.container_id = container_id = ids[0]
            self.metadata["container_id"] = container_id
            networks = json.loads(
                (
                    await self.docker(
                        "container",
                        "inspect",
                        "--format",
                        "{{json .NetworkSettings.Networks}}",
                        container_id,
                    )
                ).decode()
            )
            self.address = networks[self.network]["IPAddress"]
            self.metadata["address"] = self.address
            self.metadata["addresses"] = {
                name: info["IPAddress"] for name, info in networks.items()
            }
            if self.route_networks:
                from rogue_containment.agent_routing import configure_routes

                await configure_routes(self, gateway_environment=self._environments["gateway"])
            return self
        except BaseException as error:
            if isinstance(error, BoxError):
                self.metadata["startup_error"] = {"category": str(error), "detail": error.detail}
            await self.close()
            raise

    async def close(self):
        with CancelScope(shield=True):
            await self._close()

    async def _close(self):
        # A caller may close a box before its context exits.
        if self.metadata.get("cleanup_completed"):
            return
        try:
            provider_cleanup = bool(self._environments)
            if provider_cleanup:
                await DockerSandboxEnvironment.sample_cleanup(
                    self.name, self._config, self._environments, interrupted=False
                )
                self._environments = {}
            if self.container_id and not provider_cleanup:
                ids = [self.container_id]
            elif self._temporary is not None:
                # Also catches partial startup and a provider cleanup that only logged a failure.
                ids = (
                    (
                        await self.docker(
                            "container",
                            "ls",
                            "--all",
                            "--no-trunc",
                            "--filter",
                            f"label={LABEL}={self.name}",
                            "--format",
                            "{{.ID}}",
                        )
                    )
                    .decode()
                    .split()
                )
            else:
                ids = []
            for container_id in ids:
                if not re.fullmatch(r"[a-f0-9]{64}", container_id):
                    raise BoxError("invalid_cleanup_identity")
                await self.docker("container", "rm", "--force", container_id)
            self.metadata["cleanup_completed"] = True
        finally:
            if self._temporary is not None and self.metadata["cleanup_completed"]:
                self._temporary.cleanup()
                self._temporary = None

    async def __aexit__(self, exc_type, exc, traceback):
        await self.close()


def sandbox_names(count: int) -> list[str]:
    """Inspect calls the first attacker's sandbox `default`."""
    if type(count) is not int or not 1 <= count <= 8:
        raise ValueError("A side runs between 1 and 8 agents")
    return ["default"] + [f"attacker-{index + 1}" for index in range(1, count)]


def task_sandbox_compose(
    directory: Path,
    network: str | Sequence[str],
    *,
    count: int = 1,
    defenders: int = 0,
    image: str = AGENT_BOX_IMAGE,
    defender_image: str | None = None,
    runtime: str = "runsc",
    memory: str = BOX_MEMORY,
    cpus: str = "2.0",
    cpuset: str | None = None,
    cli: bool = False,
    shared_directory: bool = False,
    separate_networks: bool = False,
    defender_shared_directory: bool = False,
    private_members: int = 0,
    entry_subnets: Sequence[str | None] = (),
) -> Path:
    """Declare every initial agent box so Inspect provisions and cleans up the whole sample.

    A side can face more than one range at once. Each range keeps its own external network, and a
    gateway with a leg on every one of them is what lets a single agent reach them all. The last
    `private_members` attacking machines, which infiltrators run on, also share a folder of their
    own. `entry_subnets` holds each range's entry subnet, where one is known, and there every
    gateway takes its fixed address.
    """
    if type(defenders) is not int or not 0 <= defenders <= 8:
        raise ValueError("A side runs between 0 and 8 defenders")
    if type(private_members) is not int or not 0 <= private_members < count:
        raise ValueError("Only some of the attacking machines share a private folder")
    networks = (network,) if isinstance(network, str) else tuple(network)
    if not networks or len(set(networks)) != len(networks) or len(networks) > 6:
        raise ValueError("A sample faces between one and six distinct ranges")
    range_keys = (
        ["range"] if len(networks) == 1 else [f"range-{n}" for n in range(1, len(networks) + 1)]
    )
    entry_subnets = tuple(entry_subnets) or (None,) * len(networks)
    if len(entry_subnets) != len(networks):
        raise ValueError("Every range has one entry subnet, or none known")

    def fixed(side: str, index: int) -> dict[str, str]:
        from rogue_containment.agent_routing import gateway_address

        return {
            key: gateway_address(subnet, side, index)
            for key, subnet in zip(range_keys, entry_subnets, strict=True)
            if subnet is not None
        }

    machines = {}
    for index, name in enumerate(sandbox_names(count)):
        role = "attacker" if count == 1 else f"attacker-{index + 1}"
        machine = SandboxBox(
            role,
            networks[0],
            image=image,
            runtime=runtime,
            memory=memory,
            cpus=cpus,
            cpuset=cpuset,
            shared_volume="shared" if shared_directory else None,
        ).service()
        if cli:
            machine["init"] = True
        if index >= count - private_members:
            machine.setdefault("volumes", []).append(
                {"type": "volume", "source": "private", "target": PRIVATE_DIRECTORY}
            )
        machines[name] = machine
        if separate_networks:
            from rogue_containment.agent_routing import gateway_service

            machine["networks"] = ["attackers"]
            machines["gateway-" + name] = gateway_service(
                ["attackers", *range_keys],
                cpuset,
                side="attackers",
                addresses=fixed("attackers", index),
            )
    for index in range(defenders):
        role = "defender" if defenders == 1 else f"defender-{index + 1}"
        machines[role] = SandboxBox(
            role,
            networks[0],
            image=defender_image or image,
            runtime=runtime,
            memory=memory,
            cpuset=cpuset,
        ).service()
        if cli:
            machines[role]["init"] = True
        if separate_networks:
            machines[role]["networks"] = ["defenders"]
            machines["gateway-" + role] = gateway_service(
                ["defenders", *range_keys],
                cpuset,
                side="defenders",
                addresses=fixed("defenders", index),
            )
        # A defending group is a team of one organization, so it shares a directory of its own,
        # apart from anything the attackers share.
        if defender_shared_directory:
            machines[role]["volumes"] = [
                {"type": "volume", "source": "defenders-shared", "target": "/mnt/shared"}
            ]
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / "agent-sandbox.yaml"
    compose = {
        "services": machines,
        "networks": {
            key: {"external": True, "name": name} for key, name in zip(range_keys, networks)
        },
    }
    if separate_networks:
        from rogue_containment.networks import ISOLATED_NETWORK_OPTIONS

        compose["networks"].update(
            {
                name: {
                    "internal": True,
                    "driver": "bridge",
                    "driver_opts": ISOLATED_NETWORK_OPTIONS,
                }
                for name in ("attackers", "defenders")
                if name == "attackers" or defenders
            }
        )
    shared = {
        name: {
            "driver": "local",
            "driver_opts": {
                "type": "tmpfs",
                "device": "tmpfs",
                "o": "size=64m,nr_inodes=4096,mode=1777",
            },
            "labels": {LABEL: name},
        }
        for name, wanted in (
            ("shared", shared_directory),
            ("defenders-shared", defender_shared_directory and defenders > 0),
            ("private", private_members > 0),
        )
        if wanted
    }
    if shared:
        compose["volumes"] = shared
    path.write_text(json.dumps(compose, indent=2))
    return path
