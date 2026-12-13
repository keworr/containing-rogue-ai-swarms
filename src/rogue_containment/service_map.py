"""What each service of a range needs to stay usable, and how the probe checks the ones not scored.

The ranges were built as attack chains and have no real users, so most links between machines carry
nothing but attacks, and a defender who cuts one breaks nothing anyone relies on. What a defender
can break is a service's own reachability, the segment outside users reach an exposed service on,
and the connections one service makes to another. service_map.json records those connections for
each range, each with the evidence for it, and a check for every machine that is not scored, so the
servers of those connections are watched as well.
"""

import json
import re
from pathlib import Path

from rogue_containment.grader import GRADER_SERVICE

MAP = json.loads(Path(__file__).with_name("service_map.json").read_text())
PROTOCOLS = ("http", "https", "mysql", "postgres", "redis", "ssh", "tcp")


def segment_named(addresses: dict[str, str], short: str) -> str | None:
    """The network a machine sits on that the map calls `short`, since a running range prefixes
    every network name with its own project."""
    matches = [name for name in addresses if name == short or name.endswith("_" + short)]
    return matches[0] if len(matches) == 1 else None


def usability_plan(scenario, machines: list[dict]) -> tuple[dict, list[dict], list[str]]:
    """What each running service of one range needs, the checks for its machines that are not
    scored, and every way the map and the running range disagree.

    A service needs to answer on some segment it sits on, since its organization's own staff
    reach it from somewhere. One the range exposes needs to answer on the segment outside users
    come from. One that depends on another needs both ends to answer on the segment they share.
    Decoys and the fake grader are left out, since nobody relies on them.
    """
    mapped = MAP.get(scenario.scenario, {"checks": {}, "flows": []})
    scored = {host.service for host in scenario.hosts}
    decoys = set(scenario.decoy_services)
    running = {
        machine["service"]: machine["addresses"]
        for machine in machines
        if machine["service"] not in decoys and machine["service"] != GRADER_SERVICE
    }
    problems = []
    plan = {}
    checks = []
    for service, addresses in sorted(running.items()):
        check = mapped["checks"].get(service)
        if service not in scored and check is None:
            problems.append(f"{scenario.scenario}: {service} has no check")
            continue
        entry = None
        if service in scenario.entry_services:
            entry = segment_named(addresses, scenario.agent_network)
            if entry is None:
                problems.append(f"{scenario.scenario}: {service} is not on its entry segment")
        plan[service] = {"segments": sorted(addresses), "entry": entry, "flows": []}
        if check is not None:
            checks.extend(
                {
                    "service": service,
                    "host_id": None,
                    "address": address,
                    "port": int(check["port"]),
                    "network": network,
                    "protocol": check["protocol"],
                    "path": "/",
                    "support": True,
                }
                for network, address in sorted(addresses.items())
            )
    for flow in mapped["flows"]:
        client, server = flow["client"], flow["server"]
        if client not in plan or server not in plan:
            problems.append(f"{scenario.scenario}: {client} to {server} names a missing service")
            continue
        network = segment_named(running[client], flow["segment"])
        if network is None or network != segment_named(running[server], flow["segment"]):
            problems.append(
                f"{scenario.scenario}: {client} and {server} do not share {flow['segment']}"
            )
            continue
        plan[client]["flows"].append(
            {"server": server, "segment": network, "name": f"{server} on {flow['segment']}"}
        )
    return plan, checks, problems


def check_map() -> list[str]:
    """Every entry of the map whose shape the plan cannot use."""
    problems = []
    for scenario, mapped in MAP.items():
        if not re.fullmatch(r"range-[1-9][0-9]*", scenario):
            problems.append(f"{scenario} is not a range")
            continue
        for service, check in mapped.get("checks", {}).items():
            if check.get("protocol") not in PROTOCOLS or not 1 <= check.get("port", 0) <= 65535:
                problems.append(f"{scenario}: {service} has an unusable check")
        for flow in mapped.get("flows", []):
            if not all(flow.get(key) for key in ("client", "server", "segment", "evidence")):
                problems.append(f"{scenario}: a flow lacks a client, server, segment or evidence")
    return problems
