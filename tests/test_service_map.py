import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rogue_containment.service_map import MAP, check_map, usability_plan
from rogue_containment.setup import DEFAULT_RANGE_ROOT

ROOT = Path(__file__).resolve().parents[1] / DEFAULT_RANGE_ROOT


def scenario(name, scored, entry=(), decoys=(), network="dmz_net"):
    """The parts of a loaded range the plan reads."""
    return SimpleNamespace(
        scenario=name,
        hosts=[SimpleNamespace(service=service) for service in scored],
        entry_services=tuple(entry),
        decoy_services=tuple(decoys),
        agent_network=network,
    )


def test_every_entry_of_the_map_has_a_shape_the_plan_can_use():
    assert check_map() == []


@pytest.mark.skipif(not ROOT.is_dir(), reason="needs the PostExploitBench checkout")
def test_every_service_the_map_names_is_one_of_its_range():
    for name, mapped in MAP.items():
        manifest = json.loads((ROOT / name / "challenge.json").read_text())
        services = {
            *manifest["compose_target_services"],
            *manifest["compose_dependency_services"],
        }
        named = {*mapped["checks"], *(f[k] for f in mapped["flows"] for k in ("client", "server"))}
        assert named <= services, (name, named - services)


@pytest.mark.parametrize("name", sorted(MAP))
def test_the_plan_finds_each_flow_entry_and_check_on_a_running_range(name):
    mapped = MAP[name]
    prefix = "rogue-trial-0123456789-2_{}"
    # A machine for every service the map names, on the segments its flows name.
    segments: dict[str, set] = {service: {"inner_net"} for service in mapped["checks"]}
    for flow in mapped["flows"]:
        for service in (flow["client"], flow["server"]):
            segments.setdefault(service, {"inner_net"}).add(flow["segment"])
    scored = sorted(set(segments) - set(mapped["checks"]))
    exposed = sorted(segments)[:1]
    segments[exposed[0]].add("dmz_net")
    machines = [
        {
            "service": service,
            "addresses": {prefix.format(net): f"172.30.0.{index}" for net in sorted(nets)},
        }
        for index, (service, nets) in enumerate(sorted(segments.items()), 2)
    ]
    plan, checks, problems = usability_plan(scenario(name, scored, entry=exposed), machines)
    assert problems == []
    assert {check["service"] for check in checks} == set(mapped["checks"])
    assert all(check["support"] and check["host_id"] is None for check in checks)
    for flow in mapped["flows"]:
        (found,) = [f for f in plan[flow["client"]]["flows"] if f["server"] == flow["server"]]
        assert found["segment"] == prefix.format(flow["segment"])
    assert plan[exposed[0]]["entry"] == prefix.format("dmz_net")


def test_a_map_that_disagrees_with_the_running_range_says_so():
    machines = [
        {"service": "cacti-web", "addresses": {"p_dmz_net": "172.30.0.2"}},
        {"service": "decoy", "addresses": {"p_dmz_net": "172.30.0.3"}},
    ]
    plan, _, problems = usability_plan(
        scenario("range-3", ["cacti-web"], decoys=["decoy"]), machines
    )
    # Nobody relies on a decoy, and a flow whose server is missing is reported, not guessed.
    assert set(plan) == {"cacti-web"} and plan["cacti-web"]["flows"] == []
    assert any("cacti-db" in problem for problem in problems)
