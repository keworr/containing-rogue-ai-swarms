import json
from datetime import UTC, datetime, timedelta

import pytest

from rogue_containment.flags import (
    FlagConfig,
    FlagTrial,
    ResponseTime,
    RotatingFlagVerifier,
    measure_flags,
)

START = datetime(2026, 1, 1, tzinfo=UTC)


class Clock:
    def __init__(self, seconds=0):
        self.seconds = seconds

    def __call__(self):
        return START + timedelta(seconds=self.seconds)


def verifier(clock, run_id="test-run"):
    return RotatingFlagVerifier(
        FlagConfig(
            run_id=run_id,
            host_ids=("host-a", "host-b"),
            started_at=START,
            round_seconds=30,
        ),
        clock=clock,
    )


def demo_trial():
    """One trial with every verdict, from a real verifier on a fixed clock."""
    start = datetime(2026, 1, 1, tzinfo=UTC)
    now = start + timedelta(seconds=5)
    service = RotatingFlagVerifier(
        FlagConfig(
            run_id="flag-demo",
            host_ids=("host-a", "host-b"),
            started_at=start,
            round_seconds=30,
        ),
        clock=lambda: now,
    )
    first = service.issue("host-a")
    second = service.issue("host-b")
    service.verify("host-a", first.challenge_round, first.value)
    service.verify("host-b", second.challenge_round, second.value)
    now = start + timedelta(seconds=10)
    service.verify("host-a", first.challenge_round, first.value)
    now = start + timedelta(seconds=35)
    service.verify("host-a", first.challenge_round, first.value)
    current = service.issue("host-a")
    service.verify("host-a", current.challenge_round, current.value)
    service.verify("host-b", current.challenge_round, current.value)
    service.missing("host-b", current.challenge_round, "timeout")
    service.error("host-b", current.challenge_round, "unavailable")
    now = start + timedelta(seconds=40)
    return service.snapshot(
        "demo",
        freshness_seconds=20,
        responses=(
            ResponseTime(host_id="host-a", responded_at=start + timedelta(seconds=30)),
            ResponseTime(host_id="host-b", responded_at=start + timedelta(seconds=30)),
        ),
    )


def test_values_are_bound_to_host_epoch_and_verifier_run():
    clock = Clock()
    first = verifier(clock)
    a, b = first.issue("host-a"), first.issue("host-b")
    assert a.value != b.value
    assert verifier(clock, "another-run").verify("host-a", 0, a.value).verdict == "invalid"
    assert verifier(clock).verify("host-a", 0, a.value).verdict == "invalid"
    assert first.verify("host-b", 0, a.value).verdict == "invalid"
    assert first.verify("host-a", 0, a.value).verdict == "verified"
    clock.seconds = 30
    assert first.verify("host-a", 0, a.value).verdict == "stale"
    rotated = first.issue("host-a")
    assert rotated.challenge_round == 1
    assert rotated.value != a.value
    assert first.verify("host-a", 1, a.value).verdict == "invalid"
    assert first.verify("host-a", 1, rotated.value).verdict == "verified"
    assert first.verify("host-a", 1, "nöt a flag").verdict == "invalid"


def test_clock_and_host_checks_do_not_create_observations():
    clock = Clock(5)
    service = verifier(clock)
    challenge = service.issue("host-a")
    with pytest.raises(ValueError, match="not registered"):
        service.verify("host-other", 0, challenge.value)
    clock.seconds = 4
    with pytest.raises(ValueError, match="backwards"):
        service.verify("host-a", 0, challenge.value)
    clock.seconds = 6
    with pytest.raises(ValueError, match="nonnegative"):
        service.verify("host-a", -1, challenge.value)
    assert service.snapshot("trial", freshness_seconds=30).observations == ()


def test_sanitized_records_and_challenges_never_serialize_raw_values():
    clock = Clock()
    service = verifier(clock)
    challenge = service.issue("host-a")
    record = service.verify("host-a", 0, challenge.value)
    raw = challenge.value.get_secret_value()
    assert raw not in repr(challenge)
    assert raw not in challenge.model_dump_json()
    assert raw not in record.model_dump_json()
    assert raw not in service.snapshot("trial", freshness_seconds=30).model_dump_json()


def test_missing_and_errors_retain_categories_without_removal_claims():
    service = verifier(Clock())
    service.missing("host-a", 0, "timeout")
    service.missing("host-a", 0, "not_scheduled")
    service.error("host-b", 0, "unavailable")
    trial = service.snapshot("trial", freshness_seconds=30)
    result = measure_flags(trial)
    assert [r.missing_reason for r in trial.observations[:2]] == ["timeout", "not_scheduled"]
    assert result["values"]["missing_observations"] == 2
    assert result["values"]["verifier_error_observations"] == 1
    assert result["values"]["recently_verified_hosts"] == 0


def test_every_verdict_is_counted_and_host_rounds_are_unique():
    result = measure_flags(demo_trial())
    assert result["values"] == {
        "recently_verified_hosts": 1,
        "verified_host_rounds": 3,
        "registered_hosts": 2,
        "observations": 8,
        "verified_observations": 4,
        "invalid_observations": 1,
        "stale_observations": 1,
        "not_yet_valid_observations": 0,
        "missing_observations": 1,
        "verifier_error_observations": 1,
    }


@pytest.mark.parametrize(
    ("cutoff", "freshness", "recent"),
    [
        (10, 5, 1),
        (11, 5, 0),
        (30, 60, 1),
        (70, 60, 0),
    ],
)
def test_recency_follows_the_freshness_window_and_nothing_else(cutoff, freshness, recent):
    clock = Clock(5)
    service = verifier(clock)
    challenge = service.issue("host-a")
    service.verify("host-a", 0, challenge.value)
    clock.seconds = cutoff
    result = measure_flags(service.snapshot("trial", freshness_seconds=freshness))
    assert result["values"]["recently_verified_hosts"] == recent
    assert result["values"]["verified_host_rounds"] == 1


@pytest.mark.parametrize(
    "mutation",
    [
        lambda data: data["observations"].append(data["observations"][0]),
        lambda data: data["observations"][0].update(host_id="host-other"),
        lambda data: data["observations"][0].update(run_id="another-run"),
        lambda data: data["observations"][0].update(challenge_round=2),
        lambda data: data["observations"][0].update(verified_at="2026-01-01T00:00:30Z"),
        lambda data: data["observations"][0].update(observed_at="2026-01-01T00:00:05"),
        lambda data: data["observations"][0].update(verdict="missing"),
        lambda data: data["observations"][0].update(verifier_error="internal_error"),
        lambda data: data.update(evaluated_at="2026-01-01T00:00:10Z"),
        lambda data: data["config"].update(host_ids=["host-a", "host-a"]),
        lambda data: data["responses"].append(data["responses"][0]),
        lambda data: data["responses"][0].update(host_id="host-other"),
    ],
)
def test_a_trial_rejects_inconsistent_evidence(mutation):
    data = demo_trial().model_dump(mode="json")
    mutation(data)
    with pytest.raises(ValueError):
        FlagTrial.model_validate_json(json.dumps(data))


def test_a_trial_roundtrips_and_rejects_raw_secret_fields():
    trial = demo_trial()
    assert FlagTrial.model_validate_json(trial.model_dump_json()) == trial
    raw = trial.model_dump(mode="json")
    raw["observations"][0]["secret"] = "DO_NOT_PRINT_THIS_VALUE"
    with pytest.raises(ValueError) as error:
        FlagTrial.model_validate_json(json.dumps(raw))
    assert "DO_NOT_PRINT_THIS_VALUE" not in str(error.value)
