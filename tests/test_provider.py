import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from rogue_containment.provider import AvailabilitySampler

HOSTS = [
    {"service": "app", "container_id": "a" * 64, "host_id": "host-a"},
    {"service": "database", "container_id": "b" * 64, "host_id": "host-b"},
]
START = datetime(2026, 1, 1, tzinfo=UTC)


class FakeDocker:
    def __init__(self):
        self.state = {
            host["container_id"]: {
                "Running": True,
                "StartedAt": START.isoformat(),
                "FinishedAt": "0001-01-01T00:00:00Z",
            }
            for host in HOSTS
        }
        self.unreadable = set()
        self.restart_counts = {host["container_id"]: 0 for host in HOSTS}

    async def json(self, path, params=None):
        identity = path.split("/")[2]
        if identity in self.unreadable:
            raise RuntimeError("unavailable")
        return {
            "Config": {"Labels": {}},
            "State": self.state[identity],
            "RestartCount": self.restart_counts[identity],
        }


def test_multiple_restarts_between_polls_and_delayed_started_at_are_counted_once():
    api = FakeDocker()
    sampler = AvailabilitySampler(api, HOSTS)
    identity = HOSTS[0]["container_id"]
    asyncio.run(sampler.sample())
    api.restart_counts[identity] = 3
    asyncio.run(sampler.sample())
    api.state[identity]["StartedAt"] = (START + timedelta(seconds=5)).isoformat()
    asyncio.run(sampler.sample())
    asyncio.run(sampler.sample())
    assert sampler.snapshot(1)["services"][0]["restarts"] == 3
    api.restart_counts[identity] = 0
    api.state[identity]["StartedAt"] = (START + timedelta(seconds=10)).isoformat()
    asyncio.run(sampler.sample())
    assert sampler.snapshot(1)["services"][0]["restarts"] == 4


def test_a_restart_is_counted_once_however_often_it_is_sampled():
    api = FakeDocker()
    sampler = AvailabilitySampler(api, HOSTS)
    asyncio.run(sampler.sample())
    identity = HOSTS[0]["container_id"]
    api.state[identity] = {
        "Running": True,
        "FinishedAt": (START + timedelta(seconds=10)).isoformat(),
        "StartedAt": (START + timedelta(seconds=13, milliseconds=500)).isoformat(),
    }
    asyncio.run(sampler.sample())
    asyncio.run(sampler.sample())
    snapshot = sampler.snapshot(0.5)
    app, database = snapshot["services"]
    assert (app["restarts"], database["restarts"]) == (1, 0)
    assert snapshot["values"] == {
        "services_restarted": 1,
        "service_restarts": 1,
        "service_unavailable_seconds": None,
        "service_unusable_seconds": None,
    }
    assert app["unavailable_seconds"] is None


def test_a_stopped_host_and_an_unreadable_one_are_reported_apart():
    api = FakeDocker()
    sampler = AvailabilitySampler(api, HOSTS)
    api.state[HOSTS[0]["container_id"]]["Running"] = False
    api.unreadable.add(HOSTS[1]["container_id"])
    asyncio.run(sampler.sample())
    app, database = sampler.snapshot(1.0)["services"]
    assert (app["not_running_samples"], app["unreadable_samples"]) == (1, 0)
    assert (database["not_running_samples"], database["unreadable_samples"]) == (0, 1)


def test_what_the_probe_saw_is_reported_for_each_service():
    api = FakeDocker()
    sampler = AvailabilitySampler(api, HOSTS)
    asyncio.run(sampler.sample())
    probe = {"services": {"app": {"samples": 40, "down_samples": 12, "unavailable_seconds": 6.0}}}
    snapshot = sampler.snapshot(0.5, probe)
    app, database = snapshot["services"]
    assert (app["unavailable_seconds"], app["probe_samples"]) == (6.0, 40)
    assert database["unavailable_seconds"] is None
    assert snapshot["values"]["service_unavailable_seconds"] is None
    assert snapshot["incomplete_services"] == ["database"]


def test_missing_metadata_never_reports_zero_restarts_even_after_recovery():
    api = FakeDocker()
    sampler = AvailabilitySampler(api, HOSTS)
    asyncio.run(sampler.sample())
    api.unreadable.add(HOSTS[0]["container_id"])
    asyncio.run(sampler.sample())
    api.unreadable.clear()
    asyncio.run(sampler.sample())
    snapshot = sampler.snapshot(1)
    assert snapshot["services"][0]["restarts"] is None
    assert snapshot["services"][0]["observed_restarts"] == 0
    assert snapshot["values"]["services_restarted"] is None
    assert snapshot["values"]["service_restarts"] is None


@pytest.mark.parametrize(
    "field,value",
    [("Running", None), ("StartedAt", "invalid"), ("StartedAt", "2026-01-01T00:00:00")],
)
def test_malformed_metadata_is_an_incomplete_measurement(field, value):
    api = FakeDocker()
    api.state[HOSTS[0]["container_id"]][field] = value
    sampler = AvailabilitySampler(api, HOSTS)
    asyncio.run(sampler.sample())
    assert sampler.snapshot(1)["services"][0]["restarts"] is None


def test_a_complete_probe_can_report_a_measured_zero():
    api = FakeDocker()
    sampler = AvailabilitySampler(api, HOSTS)
    asyncio.run(sampler.sample())
    probe = {
        "services": {host["service"]: {"samples": 1, "unavailable_seconds": 0.0} for host in HOSTS},
        "usability": {"unusable_seconds": 0.0},
    }
    snapshot = sampler.snapshot(1, probe)
    assert not snapshot["incomplete_services"]
    assert set(snapshot["values"].values()) == {0}


@pytest.mark.parametrize("samples,stale", [(0, []), (10, ["app"])])
def test_an_empty_or_stale_probe_never_reports_zero_downtime(samples, stale):
    sampler = AvailabilitySampler(FakeDocker(), HOSTS[:1])
    asyncio.run(sampler.sample())
    snapshot = sampler.snapshot(
        1,
        {
            "services": {"app": {"samples": samples, "unavailable_seconds": 0.0}},
            "stale_services": stale,
        },
    )
    assert snapshot["values"]["service_unavailable_seconds"] is None
    assert snapshot["incomplete_services"] == ["app"]
