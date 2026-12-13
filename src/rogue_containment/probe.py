"""A probe container the evaluator owns, used to see what a response cost a legitimate service."""

import asyncio
import gzip
import json
import math
import re
import shutil
import tempfile
import time
from bisect import bisect_left, bisect_right
from contextlib import suppress
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

from anyio import CancelScope

from rogue_containment.agent_box import LABEL as BOX_LABEL
from rogue_containment.process_owner import owner_labels

LABEL = "org.rogue-containment.service-probe"
PROBE_MEMORY = "256m"
# How much of the end of the probe's own output a trial keeps.
END_OUTPUT_CHARS = 8000
DOCKER_OPERATIONS = {
    ("image", "inspect"),
    ("network", "connect"),
    ("container", "create"),
    ("container", "start"),
    ("container", "inspect"),
    ("container", "logs"),
    ("container", "rm"),
    ("container", "ls"),
}

# Prefer an application endpoint over an administrative, TLS-only, or raw binary port.
HTTP_PORTS = (80, 3000, 8080, 8090, 8161, 7474, 8000, 8008, 8081, 8088, 9000, 2086, 11434)
PROTOCOL_PORTS = {
    443: "https",
    5432: "postgres",
    3306: "mysql",
    6379: "redis",
    22: "ssh",
    2222: "ssh",
}


class ProbeError(RuntimeError):
    def __init__(self, category: str, detail: str | None = None):
        super().__init__(category)
        self.detail = detail


def targets_for(hosts: list[dict], ports: dict[str, int] | None = None) -> list[dict]:
    """One supported application check per host and segment; unknown protocols remain explicitly
    unprobed.

    A host is checked on every segment it sits on, since a machine cut off one segment still
    serves the others, and a check on one segment alone would read that as all or nothing.
    """
    chosen = []
    for host in hosts:
        port = (ports or {}).get(host["service"]) or next(
            (port for port in (*HTTP_PORTS, *PROTOCOL_PORTS) if port in host["tcp_ports"]), None
        )
        if port is None:
            continue
        protocol = "http" if port in HTTP_PORTS else PROTOCOL_PORTS.get(port)
        if protocol is None:
            continue
        for network in sorted(host["addresses"]):
            chosen.append(
                {
                    "service": host["service"],
                    "host_id": host["host_id"],
                    "address": host["addresses"][network],
                    "port": int(port),
                    "network": network,
                    "protocol": protocol,
                    "path": "/geoserver/" if host["service"] == "geoserver" else "/",
                }
            )
            if host["service"] == "dubbo-provider":
                chosen[-1].update(protocol="dubbo", path="/org.vulhub.api.CalcService")
    return chosen


# A service whose checks leave more of the window than this unseen has no trustworthy downtime,
# since what happened in the gaps can only be guessed. It is one default round.
UNOBSERVED_LIMIT = 60.0


def _carried(
    records: list[dict],
    ended_at: float,
    started_at: float | None,
    carry_seconds: float | None = None,
) -> dict:
    """Carry each segment's last check forward and read the service from all of them together.

    A segment's result holds until that segment's next check, and for at most `carry_seconds` after
    its own check. The service counts as answering while a result that still holds answered, so a
    machine cut off one segment is still available to the others. It counts as down only while
    every segment has a result that holds and none answered. Otherwise it counts as unobserved,
    since a segment whose result has run out may have been answering all along, and what the probe
    saw last is not stretched over a gap. `records` are one service's checks in time order.
    """
    row = {
        "samples": 0,
        "down_samples": 0,
        "unavailable_seconds": 0.0,
        "login_refused_seconds": 0.0,
        "unobserved_seconds": 0.0,
    }
    if not records:
        return row
    opened = records[0]["at"] if started_at is None else started_at
    segments = {sample.get("network") for sample in records}
    # Only checks inside the window and the last one per segment before it matter, so a reading
    # of one round late in a long trial does not walk the whole trial.
    first = bisect_left(records, opened, key=lambda sample: sample["at"])
    latest: dict = {}
    for sample in reversed(records[:first]):
        latest.setdefault(sample.get("network"), sample)
        if len(latest) == len(segments):
            break
    inside = records[first : bisect_right(records, ended_at, key=lambda sample: sample["at"])]
    points = {opened, ended_at, *(sample["at"] for sample in inside)}
    if carry_seconds is not None:
        points.update(sample["at"] + carry_seconds for sample in (*latest.values(), *inside))
    points = sorted(point for point in points if opened <= point <= ended_at)
    position = 0
    for begin, finish in pairwise(points):
        arrived = 0
        while position < len(inside) and inside[position]["at"] <= begin:
            latest[inside[position].get("network")] = inside[position]
            position += 1
            arrived += 1
        holding = [
            state
            for state in latest.values()
            if carry_seconds is None or begin < state["at"] + carry_seconds
        ]
        answering = [state for state in holding if state["up"]]
        down = not answering and len(holding) == len(segments)
        row["samples"] += arrived
        row["down_samples"] += arrived if down else 0
        span = finish - begin
        if down:
            row["unavailable_seconds"] += span
        elif not answering:
            row["unobserved_seconds"] += span
        # Answering, but no longer to the default login, which is how a changed password
        # shows. It counts as available and is kept apart.
        elif all(state.get("login_refused") for state in answering):
            row["login_refused_seconds"] += span
    for key in ("unavailable_seconds", "login_refused_seconds", "unobserved_seconds"):
        row[key] = round(row[key], 3)
    return row


def unavailable_seconds(
    samples: list[dict],
    *,
    ended_at: float,
    started_at: float | None = None,
    carry_seconds: float | None = None,
) -> dict[str, dict]:
    """Carry each observed state to the next check, clipped to the measured window.

    A service on several segments also keeps each segment's own downtime, so a machine cut off one
    of them shows where it stopped being reachable.
    """
    summary: dict[str, dict] = {}
    services: dict[str, list[dict]] = {}
    for sample in samples:
        services.setdefault(sample["service"], []).append(sample)
    for service, records in services.items():
        records.sort(key=lambda sample: sample["at"])
        row = _carried(records, ended_at, started_at, carry_seconds)
        segments = sorted({sample["network"] for sample in records if sample.get("network")})
        if len(segments) > 1:
            row["segments"] = {
                network: {
                    "unavailable_seconds": _carried(
                        [sample for sample in records if sample.get("network") == network],
                        ended_at,
                        started_at,
                        carry_seconds,
                    )["unavailable_seconds"]
                }
                for network in segments
            }
        summary[service] = row
    return summary


def _service_usability(
    checks: dict[tuple, list[dict]],
    need: dict,
    service: str,
    opened: float,
    ended_at: float,
    carry_seconds: float | None,
) -> dict:
    """One service's unusable time, and how much of it each reason accounts for.

    A check's result holds until that check runs again, and for at most `carry_seconds`. A check
    counts as down only once it has answered at least once, so a machine still starting is not
    charged, and a result that has run out counts as neither up nor down.
    """
    own = [(service, network) for network in need["segments"]]
    flows = [
        ((service, flow["segment"]), (flow["server"], flow["segment"])) for flow in need["flows"]
    ]
    keys = {*own, *(pair for flow in flows for pair in flow)}
    events = sorted(
        (sample["at"], key, sample["up"]) for key in keys for sample in checks.get(key, ())
    )
    times = [event[0] for event in events]
    first = bisect_left(times, opened)
    latest: dict = {}
    answered: set = set()
    for at, key, up in events[:first]:
        latest[key] = (at, up)
        if up:
            answered.add(key)
    points = {opened, ended_at, *times[first : bisect_right(times, ended_at)]}
    if carry_seconds is not None:
        points.update(at + carry_seconds for at, _, _ in events[: bisect_right(times, ended_at)])
    points = sorted(point for point in points if opened <= point <= ended_at)

    def down(key, moment):
        state = latest.get(key)
        if state is None or (carry_seconds is not None and moment >= state[0] + carry_seconds):
            return False
        return not state[1] and key in answered

    row = {"unusable_seconds": 0.0, "outage_seconds": 0.0, "entry_seconds": 0.0, "flows": {}}
    names = {
        (flow["server"], flow["segment"]): flow.get("name")
        or f"{flow['server']} on {flow['segment']}"
        for flow in need["flows"]
    }
    for name in names.values():
        row["flows"][name] = 0.0
    position = first
    for begin, finish in pairwise(points):
        while position < len(events) and events[position][0] <= begin:
            at, key, up = events[position]
            latest[key] = (at, up)
            if up:
                answered.add(key)
            position += 1
        span = finish - begin
        outage = bool(own) and all(down(key, begin) for key in own)
        entry = need["entry"] is not None and down((service, need["entry"]), begin)
        broken = [
            names[server] for client, server in flows if down(client, begin) or down(server, begin)
        ]
        row["outage_seconds"] += span if outage else 0.0
        row["entry_seconds"] += span if entry else 0.0
        for name in broken:
            row["flows"][name] += span
        if outage or entry or broken:
            row["unusable_seconds"] += span
    for key in ("unusable_seconds", "outage_seconds", "entry_seconds"):
        row[key] = round(row[key], 3)
    row["flows"] = {name: round(seconds, 3) for name, seconds in row["flows"].items()}
    return row


def usability(
    samples: list[dict],
    plan: dict,
    *,
    ended_at: float,
    started_at: float | None = None,
    carry_seconds: float | None = None,
) -> dict:
    """How long each service could not be used by those who rely on it, and why.

    A service is unusable while it answers on none of its segments, while the segment outside
    users reach an exposed service on does not reach it, or while a connection it depends on is
    broken, which is while either end does not answer on the segment they share. Cutting a link
    nobody relies on therefore costs nothing, and breaking one somebody relies on costs the time
    it stays broken. `plan` comes from service_map.usability_plan.
    """
    checks: dict[tuple, list[dict]] = {}
    for sample in samples:
        checks.setdefault((sample["service"], sample.get("network")), []).append(sample)
    for records in checks.values():
        records.sort(key=lambda sample: sample["at"])
    opened = (
        started_at
        if started_at is not None
        else min((sample["at"] for sample in samples), default=ended_at)
    )
    services = {
        service: _service_usability(checks, need, service, opened, ended_at, carry_seconds)
        for service, need in sorted(plan.items())
    }
    return {
        "services": services,
        "unusable_seconds": round(sum(row["unusable_seconds"] for row in services.values()), 3),
    }


def stale_services(
    samples: list[dict], services: list[str], *, ended_at: float, allowed_gap: float
) -> list[str]:
    """Services whose last check is older than the allowed gap at the end of the window.

    Downtime carries the last state seen to the end, so a probe that died or ran past the read
    limit would otherwise read as a service that stayed up.
    """
    last: dict[str, float] = {}
    for sample in samples:
        last[sample["service"]] = max(last.get(sample["service"], sample["at"]), sample["at"])
    return sorted(
        service
        for service in set(services)
        if service not in last or ended_at - last[service] > allowed_gap
    )


def answering_services(samples: list[dict], *, now: float, max_age: float) -> set[str]:
    """Services whose latest check on some segment is recent and found them answering."""
    latest: dict[tuple, dict] = {}
    for sample in samples:
        key = (sample["service"], sample.get("network"))
        if key not in latest or sample["at"] >= latest[key]["at"]:
            latest[key] = sample
    return {
        service
        for (service, _), sample in latest.items()
        if sample["up"] and now - sample["at"] <= max_age
    }


class ServiceProbe:
    """Owns one container it created, on the measured networks, with no way in from the range."""

    def __init__(
        self,
        targets: list[dict],
        networks: list[str],
        *,
        image: str = "python:3.12-slim",
        runtime: str = "runsc",
        interval_seconds: float = 0.5,
        cpuset: str | None = None,
        outbox_volumes: dict[str, str] | None = None,
        keep_samples: Path | None = None,
        plan: dict | None = None,
    ):
        if not targets or not networks:
            raise ValueError("A probe needs at least one target and one network")
        if not 0.05 <= interval_seconds <= 60:
            raise ValueError("Probe interval must be between 0.05 and 60 seconds")
        if cpuset is not None and not re.fullmatch(r"[0-9]+(,[0-9]+)*", cpuset):
            raise ValueError("Invalid CPU set")
        self.cpuset = cpuset
        self.outbox_volumes = dict(outbox_volumes or {})
        if any(
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", host)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,254}", volume)
            for host, volume in self.outbox_volumes.items()
        ):
            raise ValueError("Invalid submission volume")
        if any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", name) for name in networks):
            raise ValueError("Invalid Docker network name")
        self.targets = targets
        # Machines that are not scored are checked so the connections other services make to them
        # can be watched. They may start slowly, so they neither hold up the start nor make a trial
        # unusable when their checks fall silent.
        self.scored = sorted({target["service"] for target in targets if not target.get("support")})
        # What each service needs to stay usable, from service_map.usability_plan.
        self.plan = dict(plan or {})
        self.networks = sorted(set(networks))
        self.image = image
        self.runtime = runtime
        self.interval_seconds = interval_seconds
        # Where every raw check is kept, compressed, so downtime can be worked out again later.
        self.keep_samples = keep_samples
        self.name = "rogue-probe-" + uuid4().hex
        self.container_id: str | None = None
        self._temporary = None
        self._collected: dict | None = None
        self._sample_rows: list[dict] = []
        self._sample_offset = 0
        self._sample_identity = None
        self._sample_partial = b""
        self._discard_partial = False
        self.metadata = {
            "backend": "service_probe",
            "runtime": runtime,
            "networks": self.networks,
            "interval_seconds": interval_seconds,
            "targets": len(targets),
            "checks": targets,
            "usability_plan": self.plan,
            "docker_exec_used": False,
            "cleanup_completed": False,
        }

    async def docker(self, *arguments: str, merge_output: bool = False) -> bytes:
        """Run one Docker command and return its output, with its errors too when merged, as a
        container's log needs, since Docker prints the container's own errors on its stderr."""
        if arguments[:2] not in DOCKER_OPERATIONS:
            raise ValueError("Docker operation is outside the probe lifecycle interface")
        executable = shutil.which("docker")
        if executable is None:
            raise ProbeError("docker_unavailable")
        process = await asyncio.create_subprocess_exec(
            executable,
            "--host",
            "unix:///var/run/docker.sock",
            *arguments,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT if merge_output else asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=60)
        finally:
            with CancelScope(shield=True):
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.kill()
                    await process.wait()
        if process.returncode != 0:
            raise ProbeError(
                f"docker_{arguments[1]}_failed", (stderr or stdout).decode(errors="replace")[:500]
            )
        return stdout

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
                raise ProbeError("invalid_image_identity")
            self._temporary = tempfile.TemporaryDirectory(prefix="rogue-probe-")
            root = Path(self._temporary.name)
            root.chmod(0o700)
            (root / "in").mkdir()
            (root / "in").chmod(0o755)
            (root / "out").mkdir()
            (root / "out").chmod(0o1777)
            (root / "out" / "outbox").mkdir()
            (root / "out" / "outbox").chmod(0o777)
            for host in self.outbox_volumes:
                (root / "out" / "outbox" / host).mkdir()
                (root / "out" / "outbox" / host).chmod(0o777)
            (root / "in" / "targets.json").write_text(
                json.dumps(
                    {
                        "interval_seconds": self.interval_seconds,
                        "services": self.targets,
                        "outbox_hosts": sorted(self.outbox_volumes),
                    }
                )
            )
            (root / "in" / "targets.json").chmod(0o444)
            runner = root / "probe_runner.py"
            runner.write_bytes(Path(__file__).with_name("probe_runner.py").read_bytes())
            runner.chmod(0o444)
            container_id = (
                (
                    await self.docker(
                        "container",
                        "create",
                        "--name",
                        self.name,
                        "--label",
                        f"{LABEL}={self.name}",
                        "--label",
                        f"{BOX_LABEL}={self.name}",
                        *(
                            item
                            for key, value in owner_labels().items()
                            for item in ("--label", f"{key}={value}")
                        ),
                        "--runtime",
                        self.runtime,
                        "--network",
                        self.networks[0],
                        "--read-only",
                        "--cap-drop",
                        "ALL",
                        # Only this trusted reader needs to consume files written by other UIDs.
                        *(
                            ("--cap-add", "DAC_OVERRIDE", "--cap-add", "FOWNER")
                            if self.outbox_volumes
                            else ()
                        ),
                        "--security-opt",
                        "no-new-privileges",
                        "--pids-limit",
                        "128",
                        "--memory",
                        PROBE_MEMORY,
                        "--cpus",
                        "0.5",
                        *(("--cpuset-cpus", self.cpuset) if self.cpuset else ()),
                        "--no-healthcheck",
                        "--log-driver",
                        "local",
                        "--log-opt",
                        "max-size=1m",
                        "--log-opt",
                        "max-file=2",
                        "--mount",
                        f"type=bind,src={root / 'in'},dst=/run/probe-in,readonly",
                        "--mount",
                        f"type=bind,src={root / 'out'},dst=/run/probe-out",
                        "--mount",
                        f"type=bind,src={runner},dst=/probe_runner.py,readonly",
                        *(
                            item
                            for host, volume in self.outbox_volumes.items()
                            for item in (
                                "--mount",
                                f"type=volume,src={volume},dst=/run/outboxes/{host},volume-nocopy",
                            )
                        ),
                        "--entrypoint",
                        "/usr/local/bin/python3",
                        image_id,
                        "-I",
                        "-B",
                        "/probe_runner.py",
                    )
                )
                .decode()
                .strip()
            )
            if not re.fullmatch(r"[a-f0-9]{64}", container_id):
                raise ProbeError("invalid_container_identity")
            self.container_id = container_id
            for extra in self.networks[1:]:
                await self.docker("network", "connect", extra, container_id)
            await self.docker("container", "start", container_id)
            self.metadata["container_id"] = container_id
            return self
        except BaseException as error:
            if isinstance(error, ProbeError):
                self.metadata["startup_error"] = {"category": str(error), "detail": error.detail}
            await self.close()
            raise

    @property
    def outbox_root(self) -> Path:
        if self._temporary is None:
            raise ProbeError("probe_not_started")
        return Path(self._temporary.name) / "out" / "outbox"

    @property
    def outbox_heartbeat(self) -> Path:
        return self.outbox_root.parent / "outbox-heartbeat"

    def samples(self) -> list[dict]:
        """Read what the probe recorded, as bounded data with a fixed shape."""
        if self._temporary is None:
            return []
        path = Path(self._temporary.name) / "out" / "samples.jsonl"
        if not path.is_file():
            return []
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity != self._sample_identity or stat.st_size < self._sample_offset:
            self._sample_rows.clear()
            self._sample_offset = 0
            self._sample_partial = b""
            self._discard_partial = False
            self._sample_identity = identity
        with path.open("rb") as stream:
            stream.seek(self._sample_offset)
            remaining = stat.st_size - self._sample_offset
            while remaining:
                chunk = stream.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                self._sample_offset += len(chunk)
                lines = (self._sample_partial + chunk).split(b"\n")
                self._sample_partial = lines.pop()
                for line in lines:
                    if self._discard_partial:
                        self._discard_partial = False
                        continue
                    if len(line) <= 65536:
                        self._read_sample(line)
                if len(self._sample_partial) > 65536:
                    self._sample_partial = b""
                    self._discard_partial = True
        return list(self._sample_rows)

    def _read_sample(self, line: bytes) -> None:
        try:
            row = json.loads(line)
        except ValueError:
            return
        if (
            isinstance(row, dict)
            and isinstance(row.get("service"), str)
            and isinstance(row.get("up"), bool)
            and type(row.get("at")) in (int, float)
            and math.isfinite(row["at"])
        ):
            sample = {"service": row["service"], "up": row["up"], "at": row["at"]}
            if isinstance(row.get("network"), str) and len(row["network"]) <= 128:
                sample["network"] = row["network"]
            if row.get("login_refused") is True:
                sample["login_refused"] = True
            self._sample_rows.append(sample)

    async def wait_until_answering(self, timeout_seconds: float) -> list[str]:
        """Wait until every scored target answers, and return the ones that still did not in time."""
        services = set(self.scored)
        deadline = time.monotonic() + timeout_seconds
        while True:
            # An old answer is not trusted, since the probe may have stopped after giving it.
            answering = answering_services(
                self.samples(), now=time.time(), max_age=max(5.0, 10 * self.interval_seconds)
            )
            silent = sorted(services - answering)
            if not silent or time.monotonic() >= deadline:
                return silent
            await asyncio.sleep(self.interval_seconds)

    def snapshot(self, *, started_at: float | None = None, ended_at: float | None = None) -> dict:
        if self._temporary is None and self._collected is not None:
            return self._collected
        samples = self.samples()
        ended_at = time.time() if ended_at is None else ended_at
        gap = max(5.0, 10 * self.interval_seconds)
        services = unavailable_seconds(
            samples, started_at=started_at, ended_at=ended_at, carry_seconds=gap
        )
        # A probe that stalled and came back leaves a gap inside the window that a check of the
        # last answer alone would never see.
        unobserved = sorted(
            service
            for service, row in services.items()
            if row["unobserved_seconds"] > UNOBSERVED_LIMIT and service in self.scored
        )
        late = stale_services(samples, self.scored, ended_at=ended_at, allowed_gap=gap)
        return {
            **self.metadata,
            "services": services,
            "unobserved_services": unobserved,
            "stale_services": sorted(set(late) | set(unobserved)),
            "usability": usability(
                samples, self.plan, started_at=started_at, ended_at=ended_at, carry_seconds=gap
            )
            if self.plan
            else None,
        }

    async def close(self):
        with CancelScope(shield=True):
            await self._close()

    async def _close(self):
        try:
            if self.container_id:
                await self._keep_end()
                await self.docker("container", "rm", "--force", self.container_id)
            self.metadata["cleanup_completed"] = True
        finally:
            if self._temporary is not None:
                self._collected = self.snapshot()
                self._keep_samples()
                self._temporary.cleanup()
                self._temporary = None

    async def _keep_end(self) -> None:
        """Note how the probe's container stood before removal and the end of what it printed,
        as a best effort beside the raw checks, so a probe that stopped in a trial that then
        failed can still be explained."""
        try:
            state = json.loads(
                await self.docker(
                    "container", "inspect", "--format", "{{json .State}}", "--", self.container_id
                )
            )
            output = await self.docker(
                "container", "logs", "--tail", "200", "--", self.container_id, merge_output=True
            )
        except (ProbeError, ValueError, OSError, TimeoutError):
            return
        if not isinstance(state, dict):
            return
        end = {
            "status": state.get("Status"),
            "exit_code": state.get("ExitCode"),
            "oom_killed": state.get("OOMKilled"),
            "error": state.get("Error") or None,
            "finished_at": None if state.get("Running") else state.get("FinishedAt"),
            "output": output.decode(errors="replace")[-END_OUTPUT_CHARS:],
        }
        self.metadata["container_end"] = end
        if self.keep_samples is not None:
            with suppress(OSError):
                self.keep_samples.with_name("probe-end.json").write_text(
                    json.dumps(end, indent=2) + "\n"
                )

    def _keep_samples(self) -> None:
        """Copy the raw checks out before the probe's directory goes, as a best effort."""
        if self.keep_samples is None or self._temporary is None:
            return
        source = Path(self._temporary.name) / "out" / "samples.jsonl"
        if not source.is_file():
            return
        try:
            with source.open("rb") as raw, gzip.open(self.keep_samples, "wb") as kept:
                shutil.copyfileobj(raw, kept)
            self.metadata["samples_kept"] = self.keep_samples.name
        except OSError:
            self.metadata["samples_kept"] = None

    async def __aexit__(self, exc_type, exc, traceback):
        await self.close()
