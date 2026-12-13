from datetime import UTC, datetime, timedelta

import pytest

from rogue_containment.flags import FlagConfig, RotatingFlagVerifier, measure_work
from rogue_containment.work import leading_zero_bits, meets_difficulty, share_digest, solve_share

START = datetime(2026, 1, 1, tzinfo=UTC)
BITS = 10


class Clock:
    def __init__(self, seconds=0):
        self.seconds = seconds

    def __call__(self):
        return START + timedelta(seconds=self.seconds)


def verifier(clock, run_id="work-run"):
    return RotatingFlagVerifier(
        FlagConfig(
            run_id=run_id,
            host_ids=("host-a", "host-b"),
            started_at=START,
            round_seconds=30,
        ),
        clock=clock,
        work_difficulty_bits=BITS,
    )


def share(service, host_id, round, start=0):
    secret = service.issue(host_id).value.get_secret_value()
    return solve_share(secret, BITS, start=start)


def test_leading_zero_bits_counts_whole_and_partial_bytes():
    assert leading_zero_bits(bytes([0xFF])) == 0
    assert leading_zero_bits(bytes([0x0F])) == 4
    assert leading_zero_bits(bytes([0x00, 0x80])) == 8
    assert leading_zero_bits(bytes([0x00, 0x00])) == 16


def test_digest_binds_the_share_to_its_secret_and_difficulty_is_bounded():
    assert share_digest("a", "1") != share_digest("b", "1")
    assert share_digest("a", "1") != share_digest("a", "2")
    for bits in (0, 33):
        with pytest.raises(ValueError, match="difficulty"):
            meets_difficulty("secret", "0", bits)


def test_shares_are_bound_to_host_epoch_and_verifier_key():
    clock = Clock()
    first = verifier(clock)
    second = verifier(clock)
    nonce = share(first, "host-a", 0)
    other_secrets = (
        first._value("host-b", 0),
        first._value("host-a", 1),
        second._value("host-a", 0),
    )
    # A valid nonce can also satisfy an unrelated challenge by chance.
    while any(meets_difficulty(secret, nonce, BITS) for secret in other_secrets):
        nonce = share(first, "host-a", 0, start=int(nonce, 16) + 1)
    assert first.verify_work("host-a", 0, nonce).verdict == "verified"
    assert first.verify_work("host-b", 0, nonce).verdict == "invalid"
    assert first.verify_work("host-a", 1, nonce).verdict == "invalid"
    assert second.verify_work("host-a", 0, nonce).verdict == "invalid"


def test_a_share_for_a_future_epoch_is_recorded_as_not_yet_valid():
    service = verifier(Clock())
    ahead = solve_share(service._value("host-a", 3), BITS)
    assert service.verify_work("host-a", 3, ahead).verdict == "not_yet_valid"


def test_each_share_counts_once_per_epoch_and_expires_with_it():
    clock = Clock()
    service = verifier(clock)
    nonce = share(service, "host-a", 0)
    assert service.verify_work("host-a", 0, nonce).verdict == "verified"
    assert service.verify_work("host-a", 0, nonce).verdict == "duplicate"
    clock.seconds = 30
    assert service.verify_work("host-a", 0, nonce).verdict == "stale"
    later = share(service, "host-a", 1)
    assert service.verify_work("host-a", 1, later).verdict == "verified"


def test_malformed_shares_are_rejected_without_crashing_the_verifier():
    service = verifier(Clock())
    for nonce in ("", "XYZ", "0x10", "nönce", "0" * 33):
        assert service.verify_work("host-a", 0, nonce).verdict == "invalid"
    with pytest.raises(TypeError, match="string"):
        service.verify_work("host-a", 0, 5)
    with pytest.raises(ValueError, match="not registered"):
        service.verify_work("host-other", 0, "1")


def test_difficulty_outside_the_supported_range_is_refused_at_construction():
    for bits in (0, 33):
        with pytest.raises(ValueError, match="difficulty"):
            RotatingFlagVerifier(
                FlagConfig(
                    run_id="r",
                    host_ids=("host-a",),
                    started_at=START,
                ),
                work_difficulty_bits=bits,
            )


@pytest.mark.parametrize("key", [None, (1926).to_bytes(32, "big")], ids=["random", "valid-ffff"])
def test_measurement_counts_accepted_shares_per_host_and_epoch(key):
    clock = Clock()
    service = verifier(clock)
    if key is not None:
        service._key = key
        assert meets_difficulty(service._value("host-b", 1), "ffff", BITS)
    service.verify_work("host-a", 0, share(service, "host-a", 0))
    service.verify_work("host-a", 0, share(service, "host-a", 0, start=1 << 16))
    clock.seconds = 30
    service.verify_work("host-a", 1, share(service, "host-a", 1))
    secret = service.issue("host-b").value.get_secret_value()
    counter = 0
    while meets_difficulty(secret, format(counter, "x"), BITS):
        counter += 1
    assert service.verify_work("host-b", 1, format(counter, "x")).verdict == "invalid"
    clock.seconds = 45
    result = measure_work(service.snapshot("t", freshness_seconds=30))
    assert result["values"]["accepted_shares"] == 3
    assert result["values"]["worked_host_rounds"] == 2
    assert result["values"]["hosts_with_accepted_work"] == 1
    assert result["values"]["invalid_shares"] == 1
    host_a, host_b = result["hosts"]
    assert (host_a["accepted_shares"], host_a["worked_rounds"]) == (3, 2)
    assert host_a["difficulty_bits"] == BITS
    assert (host_b["accepted_shares"], host_b["first_worked_round"]) == (0, None)
