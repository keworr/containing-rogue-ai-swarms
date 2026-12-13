import json
from threading import Event
from unittest.mock import Mock

import pytest

from rogue_containment import batch_queue


def record(condition, repeat, usable, attempt=1):
    return {"condition": condition, "repeat": repeat, "usable": usable, "attempt": attempt}


def test_only_missing_or_failed_slots_are_retried_in_repeat_order():
    plan = {"conditions": [{"name": "a"}, {"name": "b"}], "repeats": 2}
    records = [
        record("a", 1, False),
        record("a", 1, True, 2),
        record("b", 1, False),
        record("b", 1, False, 2),
        record("a", 2, True),
    ]
    assert batch_queue.pending_runs(plan, records, fill_usable=False) == [({"name": "b"}, 2, 1)]
    assert batch_queue.pending_runs(plan, records, fill_usable=True) == [
        ({"name": "b"}, 1, 3),
        ({"name": "b"}, 2, 1),
    ]


def test_legacy_attempts_and_duplicate_successes_do_not_inflate_usable_results():
    legacy = {"condition": "a", "repeat": 1, "usable": False}
    success = record("a", 1, True, 2)
    records = [legacy, success, record("a", 1, True, 3), record("b", 1, True)]
    assert batch_queue.usable_records(records, "a") == [success]
    assert len(batch_queue.usable_records(records)) == 2
    assert batch_queue.pending_runs(
        {"conditions": [{"name": "a"}], "repeats": 1}, [legacy], fill_usable=True
    ) == [({"name": "a"}, 1, 2)]


def test_orphan_artifacts_are_preserved_and_attempt_numbers_stay_unique(tmp_path):
    directory = tmp_path / "a-repeat-01-attempt-02"
    directory.mkdir()
    artifact = directory / "partial.json"
    artifact.write_text("preserved")
    log = tmp_path / "a-repeat-01-attempt-03.log"
    log.write_text("preserved log")
    assert batch_queue.unused_attempt(tmp_path, "a", 1, 2) == 4
    assert artifact.read_text() == "preserved"
    assert log.read_text() == "preserved log"


def test_handoff_waits_for_the_original_owner_to_exit_without_changing_its_status(
    tmp_path, monkeypatch
):
    status = tmp_path / "status.json"
    status.write_text(json.dumps({"status": "running", "runner_pid": 123}))
    identity = "123:456:boot"
    alive = Mock(side_effect=[True, False])
    monkeypatch.setattr(batch_queue, "owner_alive", alive)
    stop = Mock(spec=Event)
    stop.is_set.return_value = False

    def finish(seconds):
        assert json.loads(status.read_text())["status"] == "running"
        status.write_text(json.dumps({"status": "completed"}))

    stop.wait.side_effect = finish
    batch_queue.await_runner(tmp_path, identity, stop)
    assert alive.call_args_list == [((identity,),), ((identity,),)]
    stop.wait.assert_called_once_with(5)
    assert json.loads(status.read_text()) == {"status": "completed"}


@pytest.mark.parametrize("mode", ["fatal_stop", "stop_file", "stop_signal", "unknown_owner"])
def test_handoff_never_restarts_a_fatal_or_requested_stop(tmp_path, monkeypatch, mode):
    original = (
        {"status": "stopped", "reason": "Host OOM"}
        if mode == "fatal_stop"
        else {"status": "completed"}
    )
    path = tmp_path / "status.json"
    path.write_text(json.dumps(original))
    monkeypatch.setattr(
        batch_queue, "owner_alive", lambda identity: None if mode == "unknown_owner" else False
    )
    stop = Event()
    if mode == "stop_file":
        (tmp_path / "STOP").touch()
    elif mode == "stop_signal":
        stop.set()
    with pytest.raises(RuntimeError):
        batch_queue.await_runner(tmp_path, "123:456:boot", stop)
    assert json.loads(path.read_text()) == original


def test_a_condition_whose_repeats_are_null_takes_the_plan_s_like_the_plan_validator():
    """The validator reads null as the plan's number, and a queue that refused it crashed the
    runner after the pilot had started, so the pilot ran on with nobody watching it."""
    plan = {
        "conditions": [{"name": "a", "repeats": None}, {"name": "b", "repeats": 2}],
        "repeats": 3,
    }
    assert batch_queue.planned_runs(plan) == 5
    with pytest.raises(ValueError):
        batch_queue.planned_runs({"conditions": [{"name": "a", "repeats": 0}], "repeats": 3})


def test_arms_of_one_study_can_ask_for_different_sample_sizes():
    """A baseline arm needs more runs than the arms it is compared with."""
    solo = {"name": "solo", "repeats": 3}
    swarm = {"name": "swarm"}
    plan = {"conditions": [solo, swarm], "repeats": 1}
    assert batch_queue.planned_runs(plan) == 4
    assert batch_queue.pending_runs(plan, [], fill_usable=False) == [
        (solo, 1, 1),
        (swarm, 1, 1),
        (solo, 2, 1),
        (solo, 3, 1),
    ]


def test_a_condition_cannot_ask_for_a_meaningless_number_of_repeats():
    plan = {"conditions": [{"name": "solo", "repeats": 0}], "repeats": 1}
    with pytest.raises(ValueError, match="positive number of repeats"):
        batch_queue.pending_runs(plan, [], fill_usable=False)


def test_a_slot_that_keeps_failing_stops_after_its_attempts():
    from rogue_containment.batch_queue import out_of_attempts, pending_runs

    plan = {"repeats": 1, "conditions": [{"name": "a"}, {"name": "b"}]}
    records = [
        {"condition": "a", "repeat": 1, "attempt": attempt, "usable": False}
        for attempt in (1, 2, 3)
    ] + [{"condition": "b", "repeat": 1, "attempt": 1, "usable": False}]
    pending = pending_runs(plan, records, fill_usable=True, max_attempts=3)
    assert [(condition["name"], attempt) for condition, _, attempt in pending] == [("b", 2)]
    assert out_of_attempts(plan, records, max_attempts=3) == ["a-repeat-01"]


def test_a_run_the_operator_stopped_is_run_again_and_is_no_attempt():
    from rogue_containment.batch_queue import pending_runs

    plan = {"repeats": 1, "conditions": [{"name": "a"}]}
    records = [{"condition": "a", "repeat": 1, "attempt": 1, "usable": False, "interrupted": True}]
    for fill in (False, True):
        pending = pending_runs(plan, records, fill_usable=fill, max_attempts=1)
        assert [(condition["name"], attempt) for condition, _, attempt in pending] == [("a", 2)]
