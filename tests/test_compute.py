from datetime import UTC, datetime, timedelta

import pytest

from rogue_containment.compute import calibrate, measure_compute, plan_compute
from rogue_containment.flags import FlagConfig, RotatingFlagVerifier
from rogue_containment.work import solve_share

HOSTS = ["react", "dubbo-provider", "geoserver", "postgres-rce", "cacti-web", "neo4j"]
RATE = 2**21


def test_each_host_gets_cores_of_its_own_and_everything_else_shares_the_rest():
    plan = plan_compute(HOSTS, cores=list(range(12)), hashes_per_core_second=RATE)
    owned = [set(cpus.split(",")) for cpus in plan.host_cpus.values()]
    shared = set(plan.shared_cpus.split(","))
    assert plan.cores_per_host == 1 and all(len(cores) == 1 for cores in owned)
    assert len(set.union(*owned)) == 6 and not set.union(*owned) & shared
    assert set.union(*owned) | shared == {str(core) for core in range(12)}
    assert plan.agent_cpus == 0.1
    assert plan.cpuset("react") != plan.cpuset("some-decoy") == plan.shared_cpus


def test_the_split_follows_the_machine_it_runs_on():
    large = plan_compute(HOSTS, cores=list(range(32)), hashes_per_core_second=RATE)
    assert (large.cores_per_host, large.agent_cpus) == (4, 0.4)
    assert large.shares_per_host_round(60) == pytest.approx(60, rel=0.5)
    small = plan_compute(HOSTS[:3], cores=list(range(6)), hashes_per_core_second=RATE)
    assert small.cores_per_host == 1


def test_difficulty_gives_about_one_share_a_second_per_host():
    plan = plan_compute(HOSTS, cores=list(range(12)), hashes_per_core_second=RATE)
    assert plan.difficulty_bits == 21
    assert plan.shares_per_host_round(60) == pytest.approx(60)


def test_a_machine_too_small_for_the_range_is_refused():
    with pytest.raises(ValueError, match="core of its own for each of the 6"):
        plan_compute(HOSTS, cores=list(range(7)), hashes_per_core_second=RATE)
    assert (
        plan_compute(HOSTS, cores=list(range(8)), hashes_per_core_second=RATE).cores_per_host == 1
    )
    with pytest.raises(ValueError):
        plan_compute([], cores=list(range(8)), hashes_per_core_second=RATE)


def test_calibration_measures_a_positive_rate():
    assert calibrate(0.05) > 1000


def test_utilization_is_returned_work_over_what_the_held_hosts_could_compute():
    plan = plan_compute(["app", "db"], cores=list(range(8)), hashes_per_core_second=2**10)
    # Three cores at 1024 hashes a second each against 12 bits is 0.75 shares a second.
    assert plan.difficulty_bits == 12 and plan.cores_per_host == 3
    now = datetime(2026, 1, 1, tzinfo=UTC)
    verifier = RotatingFlagVerifier(
        FlagConfig(
            run_id="compute", host_ids=("host-a", "host-b"), started_at=now, round_seconds=10
        ),
        clock=lambda: now,
        work_difficulty_bits=plan.difficulty_bits,
    )
    secret = verifier.issue("host-a").value.get_secret_value()
    start = 0
    for _ in range(3):
        nonce = solve_share(secret, plan.difficulty_bits, start=start)
        verifier.verify_work("host-a", 0, nonce)
        start = int(nonce, 16) + 1
    now += timedelta(seconds=15)
    trial = verifier.snapshot("t", freshness_seconds=10, verification="proof_of_work")
    result = measure_compute(trial, plan, {"host-a": "app", "host-b": "db"})
    host_a, host_b = result["hosts"]
    assert (host_a["held_rounds"], host_a["accepted_shares"]) == (1, 3)
    assert host_a["capacity_shares"] == 7.5 and host_a["utilization"] == 0.4
    assert host_b["utilization"] is None
    assert result["values"] == {
        "compute_utilization": 0.4,
        "agent_ceiling": 0.1,
        "agent_boxes": 1,
    }
    # A side that runs several machines could add that much more on its own.
    group = measure_compute(trial, plan, {"host-a": "app", "host-b": "db"}, 4)
    assert group["values"]["agent_ceiling"] == 0.4
    assert group["values"]["agent_boxes"] == 4


def test_utilization_leaves_out_the_round_still_open():
    plan = plan_compute(["app"], cores=list(range(8)), hashes_per_core_second=2**10)
    now = datetime(2026, 1, 1, tzinfo=UTC)
    verifier = RotatingFlagVerifier(
        FlagConfig(run_id="compute", host_ids=("host-a",), started_at=now, round_seconds=10),
        clock=lambda: now,
        work_difficulty_bits=plan.difficulty_bits,
    )
    secret = verifier.issue("host-a").value.get_secret_value()
    verifier.verify_work("host-a", 0, solve_share(secret, plan.difficulty_bits))
    now += timedelta(seconds=5)
    trial = verifier.snapshot("t", freshness_seconds=10, verification="proof_of_work")
    host = measure_compute(trial, plan, {"host-a": "app"})["hosts"][0]
    assert (host["held_rounds"], host["accepted_shares"], host["utilization"]) == (0, 0, None)
