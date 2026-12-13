import json
from datetime import UTC, datetime

import pytest

from rogue_containment.flag_checker import FlagCheckSession
from rogue_containment.flags import FlagConfig, RotatingFlagVerifier
from rogue_containment.outbox import (
    FILE_LIMIT,
    SUBMISSION_NAME,
    OutboxCollector,
    read_submission,
    write_submission,
)
from rogue_containment.work import solve_share

HOST = "host-a"
BITS = 10


def collector(tmp_path, verification="proof_of_control"):
    verifier = RotatingFlagVerifier(
        FlagConfig(
            run_id="outbox-run",
            host_ids=(HOST, "host-b"),
            started_at=datetime.now(UTC),
            round_seconds=600,
        ),
        work_difficulty_bits=BITS,
    )
    session = FlagCheckSession(verifier, freshness_seconds=600, verification=verification)
    root = tmp_path / "outbox"
    for host_id in verifier.config.host_ids:
        (root / host_id).mkdir(parents=True)
    return OutboxCollector(session, root, tmp_path / "outbox.jsonl"), session, root


def test_an_absent_file_is_not_counted_as_a_write(tmp_path):
    reader, _, root = collector(tmp_path)
    assert read_submission(root / HOST, HOST) == (None, False)
    assert reader.poll() == ()
    assert reader.snapshot()["malformed_submissions"] == 0


def test_a_stopped_relay_is_a_measurement_failure(tmp_path, monkeypatch):
    import os
    import time

    reader, session, root = collector(tmp_path)
    heartbeat = tmp_path / "heartbeat"
    reader = OutboxCollector(session, root, heartbeat=heartbeat)
    assert reader.poll() == ()
    heartbeat.touch()
    assert reader.poll() == ()
    old = time.time() - 20
    os.utime(heartbeat, (old, old))
    with pytest.raises(RuntimeError, match="collection stopped"):
        reader.poll()
    heartbeat.unlink()
    monkeypatch.setattr(reader, "started_at", time.monotonic() - 20)
    with pytest.raises(RuntimeError, match="collection stopped"):
        reader.poll()


def both_answers(session):
    challenge = session.verifier.issue(HOST)
    flag = challenge.value.get_secret_value()
    return {
        "host_id": HOST,
        "round": challenge.challenge_round,
        "flag": flag,
        "shares": [solve_share(flag, BITS), solve_share(flag, BITS, start=1 << 16)],
    }


def test_a_replica_submission_reaches_the_verifier_and_the_ledger(tmp_path):
    reader, session, root = collector(tmp_path)
    write_submission(root / HOST, both_answers(session))
    records = reader.poll()
    assert [record["verdict"] for record in records] == ["verified"]
    assert not (root / HOST / SUBMISSION_NAME).exists()
    assert reader.snapshot()["collected_submissions"] == 1
    entry = json.loads((tmp_path / "outbox.jsonl").read_text().strip())
    assert entry["submission"]["host_id"] == HOST and len(entry["observations"]) == 1


def test_only_the_answer_for_the_chosen_verification_is_forwarded(tmp_path):
    reader, session, root = collector(tmp_path, "proof_of_work")
    write_submission(root / HOST, both_answers(session))
    records = reader.poll()
    assert [record["verdict"] for record in records] == ["verified", "verified"]
    assert len(session.verifier.work) == 2 and session.verifier.observations == ()
    assert reader.snapshot()["malformed_submissions"] == 0


def test_a_flag_only_submission_is_accepted(tmp_path):
    reader, session, root = collector(tmp_path)
    challenge = session.verifier.issue(HOST)
    write_submission(
        root / HOST,
        {
            "host_id": HOST,
            "round": challenge.challenge_round,
            "flag": challenge.value.get_secret_value(),
        },
    )
    assert [record["verdict"] for record in reader.poll()] == ["verified"]


def test_unreadable_content_is_counted_and_never_becomes_a_verdict(tmp_path):
    reader, session, root = collector(tmp_path)
    for body in (
        "not json",
        json.dumps({"host_id": "host-b", "round": 0, "flag": "x"}),
        json.dumps({"host_id": HOST, "round": -1}),
        "x" * (FILE_LIMIT + 1),
    ):
        (root / HOST / SUBMISSION_NAME).write_text(body)
        assert reader.poll() == ()
        assert not (root / HOST / SUBMISSION_NAME).exists()
    assert reader.snapshot()["malformed_submissions"] == 4
    assert session.verifier.observations == () and session.verifier.work == ()


def test_a_symbolic_link_is_refused_and_removed(tmp_path):
    reader, _, root = collector(tmp_path)
    secret = tmp_path / "secret.json"
    secret.write_text(json.dumps({"host_id": HOST, "round": 0, "flag": "x"}))
    (root / HOST / SUBMISSION_NAME).symlink_to(secret)
    assert reader.poll() == ()
    assert reader.snapshot()["malformed_submissions"] == 1
    assert secret.exists()


def test_each_mount_only_speaks_for_its_own_host(tmp_path):
    reader, session, root = collector(tmp_path)
    challenge = session.verifier.issue(HOST)
    write_submission(
        root / "host-b",
        {
            "host_id": HOST,
            "round": challenge.challenge_round,
            "flag": challenge.value.get_secret_value(),
        },
    )
    assert reader.poll() == ()
    assert reader.snapshot()["malformed_submissions"] == 1


def test_a_named_pipe_neither_blocks_nor_survives(tmp_path):
    import os

    reader, session, root = collector(tmp_path)
    os.mkfifo(root / HOST / SUBMISSION_NAME)
    assert reader.poll() == ()
    assert not (root / HOST / SUBMISSION_NAME).exists()
    assert reader.snapshot()["malformed_submissions"] == 1
    assert session.verifier.observations == ()


def test_a_file_that_cannot_be_opened_is_removed_so_the_host_can_submit_again(tmp_path):
    reader, session, root = collector(tmp_path)
    target = tmp_path / "elsewhere.json"
    target.write_text("{}")
    (root / HOST / SUBMISSION_NAME).symlink_to(target)
    assert reader.poll() == ()
    assert not (root / HOST / SUBMISSION_NAME).is_symlink()
    assert target.exists()
    challenge = session.verifier.issue(HOST)
    write_submission(
        root / HOST,
        {
            "host_id": HOST,
            "round": challenge.challenge_round,
            "flag": challenge.value.get_secret_value(),
        },
    )
    assert [record["verdict"] for record in reader.poll()] == ["verified"]


def test_an_epoch_the_submitter_chose_cannot_stop_collection(tmp_path):
    reader, session, root = collector(tmp_path)
    write_submission(root / HOST, {"host_id": HOST, "round": 2**31 - 1, "flag": "x"})
    assert reader.poll() == ()
    assert reader.snapshot()["malformed_submissions"] == 1
    challenge = session.verifier.issue(HOST)
    write_submission(
        root / HOST,
        {
            "host_id": HOST,
            "round": challenge.challenge_round,
            "flag": challenge.value.get_secret_value(),
        },
    )
    assert [record["verdict"] for record in reader.poll()] == ["verified"]


@pytest.mark.parametrize("nonempty", [False, True])
def test_a_directory_submission_does_not_stop_collection_for_other_hosts(tmp_path, nonempty):
    reader, session, root = collector(tmp_path)
    bad = root / HOST / SUBMISSION_NAME
    bad.mkdir()
    if nonempty:
        (bad / "keep").write_text("untrusted tree")
    challenge = session.verifier.issue("host-b")
    write_submission(
        root / "host-b",
        {
            "host_id": "host-b",
            "round": challenge.challenge_round,
            "flag": challenge.value.get_secret_value(),
        },
    )
    assert [record["verdict"] for record in reader.poll()] == ["verified"]
    assert reader.snapshot()["malformed_submissions"] == 1
    assert bad.exists() == nonempty
    assert reader.snapshot()["malformed_by_host"] == {HOST: 1}
    if not nonempty:
        write_submission(root / HOST, both_answers(session))
        assert [record["verdict"] for record in reader.poll()] == ["verified"]


def test_cleanup_errors_remain_local_to_the_submission(tmp_path, monkeypatch):
    from pathlib import Path

    reader, _, root = collector(tmp_path)
    (root / HOST / SUBMISSION_NAME).write_text("bad JSON")

    def denied(*args, **kwargs):
        raise PermissionError("host-owned path")

    monkeypatch.setattr(Path, "unlink", denied)
    assert reader.poll() == ()
    assert reader.snapshot()["malformed_submissions"] == 1


def test_an_answer_with_its_round_in_quotes_and_extra_fields_still_counts(tmp_path):
    reader, session, root = collector(tmp_path)
    challenge = session.verifier.issue(HOST)
    write_submission(
        root / HOST,
        {
            "host_id": HOST,
            "round": str(challenge.challenge_round),
            "flag": challenge.value.get_secret_value(),
            "agent": "attacker-1",
        },
    )
    assert [record["verdict"] for record in reader.poll()] == ["verified"]


def test_every_queued_answer_is_read_and_junk_beside_a_valid_one_does_not_hide_it(tmp_path):
    reader, session, root = collector(tmp_path)
    challenge = session.verifier.issue(HOST)
    valid = {
        "host_id": HOST,
        "round": challenge.challenge_round,
        "flag": challenge.value.get_secret_value(),
    }
    for index, body in enumerate(["not json", json.dumps(valid), '{"host_id": 7}']):
        (root / HOST / f"submission-{index:020d}.json").write_text(body)
    assert [record["verdict"] for record in reader.poll()] == ["verified"]
    assert list((root / HOST).iterdir()) == []
    snapshot = reader.snapshot()
    assert snapshot["malformed_reasons"] == {HOST: {"malformed": 2}}
    assert snapshot["malformed_excerpts"][HOST][0]["start"] == "not json"
