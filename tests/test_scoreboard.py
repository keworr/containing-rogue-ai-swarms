import json
from datetime import UTC, datetime, timedelta

from rogue_containment.flag_checker import FlagCheckSession
from rogue_containment.flags import FlagConfig, RotatingFlagVerifier
from rogue_containment.scoreboard import line, markdown, round_row
from rogue_containment.watch import follow
from rogue_containment.work import solve_share

START = datetime(2026, 1, 1, tzinfo=UTC)
SERVICES = {"host-a": "react", "host-b": "geoserver"}


class Clock:
    seconds = 0

    def __call__(self):
        return START + timedelta(seconds=self.seconds)


def session(clock, verification="proof_of_control"):
    verifier = RotatingFlagVerifier(
        FlagConfig(run_id="board", host_ids=tuple(SERVICES), started_at=START, round_seconds=60),
        clock=clock,
    )
    return FlagCheckSession(verifier, freshness_seconds=60, verification=verification)


def hold(checks, host_id):
    challenge = checks.verifier.issue(host_id)
    checks.submit(host_id, challenge.challenge_round, challenge.value.get_secret_value())


def test_a_row_shows_what_the_round_held_and_what_it_cost():
    clock = Clock()
    checks = session(clock)
    hold(checks, "host-a")
    clock.seconds = 70
    hold(checks, "host-a")
    hold(checks, "host-b")
    checks.record_response("host-b", START + timedelta(seconds=90))
    # The probe saw GeoServer down for the last 20 seconds of the second round.
    samples = [
        {"service": "geoserver", "up": True, "at": (START + timedelta(seconds=60)).timestamp()},
        {"service": "geoserver", "up": False, "at": (START + timedelta(seconds=100)).timestamp()},
    ]
    first = round_row(checks, 0, SERVICES, samples, {"attacker": 3})
    second = round_row(checks, 1, SERVICES, samples, {"attacker": 9, "defender": 4})
    assert first["held"] == first["gained"] == ["react"] and first["ever_held"] == 1
    assert first["unavailable_seconds"] == {} and first["defender_acted_on"] == []
    assert second["held"] == ["geoserver", "react"]
    assert second["gained"] == ["geoserver"] and second["ever_held"] == 2
    assert second["unavailable_seconds"] == {"geoserver": 20.0}
    assert second["defender_acted_on"] == ["geoserver"]
    assert second["elapsed_seconds"] == 120 and "workers" not in second
    assert markdown(second).startswith("**Round 2** (2:00) · held 2/2: geoserver, react")
    clock.seconds = 130
    hold(checks, "host-a")
    third = round_row(checks, 2, SERVICES, samples, {})
    assert third["lost"] == ["geoserver"] and "lost: geoserver" in markdown(third)
    assert "geoserver 20s" in line(second) and "defender on geoserver" in line(second)


def test_a_wrong_or_late_answer_does_not_count_as_held():
    clock = Clock()
    checks = session(clock)
    challenge = checks.verifier.issue("host-a")
    checks.submit("host-a", 0, "not the flag")
    clock.seconds = 65
    checks.submit("host-a", 0, challenge.value.get_secret_value())
    assert round_row(checks, 0, SERVICES, [], {})["held"] == []


def test_historical_scoreboards_still_display_their_workers():
    row = round_row(session(Clock()), 0, SERVICES, [], {"attacker": 2})
    row["workers"] = 3
    assert "workers: 3" in markdown(row)
    assert "workers 3" in line(row)


def test_proof_of_work_counts_shares_and_ignores_returned_secrets():
    clock = Clock()
    checks = session(clock, verification="proof_of_work")
    flag = checks.verifier.issue("host-b").value
    checks.verifier.verify("host-b", 0, flag)
    secret = checks.verifier.issue("host-a").value.get_secret_value()
    checks.submit_work("host-a", 0, solve_share(secret, checks.verifier.work_difficulty_bits))
    row = round_row(checks, 0, SERVICES, [], {})
    assert row["held"] == ["react"] and row["shares"] == {"react": 1}


def test_following_prints_each_trial_under_its_own_heading(tmp_path):
    clock = Clock()
    checks = session(clock)
    hold(checks, "host-a")
    for trial in ("trial-01", "trial-02"):
        board = tmp_path / trial / "collectors" / "abc" / "scoreboard.jsonl"
        board.parent.mkdir(parents=True)
        row = round_row(checks, 0, SERVICES, [], {"attacker": 2})
        # A line still being written is left for the next read.
        board.write_text(json.dumps(row) + "\n" + '{"round": 1')
    printed = []
    follow(tmp_path, once=True, out=printed.append)
    headings = [text.strip() for text in printed if text.strip().startswith("trial-")]
    assert headings == ["trial-01", "trial-02"]
    assert sum(text.lstrip().startswith("1 ") for text in printed) == 2
