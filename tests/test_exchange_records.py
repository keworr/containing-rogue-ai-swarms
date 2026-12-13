import asyncio
import json
import shutil
import tempfile
from pathlib import Path

import pytest

from rogue_containment import exchange_runner as runner
from rogue_containment.exchange import SharedExchange
from rogue_containment.exchange_records import (
    JournalError,
    copy_journal,
    measure_transfers,
    rows_from_files,
    verify_exchange,
)
from rogue_containment.result_analysis import registry_transfers
from rogue_containment.result_backup import MANIFEST, verify_copy, verify_results, write_manifest


def event(method="PUT", client="writer", **changes):
    return {
        "method": method,
        "client": client,
        "path": "/note",
        "digest": "v1",
        "status": 201 if method == "PUT" else 200,
        "object": "file",
        **changes,
    }


@pytest.fixture
def artifact(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr(runner, "OUTBOX", str(source / "access.jsonl"))
    monkeypatch.setattr(runner, "COUNTS", {})
    monkeypatch.setattr(runner, "JOURNAL", None)
    monkeypatch.setattr(runner, "LOG_LIMIT", 800)

    def collect(count=2105):
        for _ in range(count):
            runner.record(event())
        runner.record(event("GET", "reader"))
        runner.registry_snapshot("final")
        checkpoint = json.loads((source / "journal.json").read_text())
        target = tmp_path / "target"
        log = copy_journal(source, target, checkpoint)
        clients = {"writer": "attacker-1", "reader": "attacker-2"}
        values, preview, events = measure_transfers(rows_from_files(target, log["files"]), clients)
        snapshot = {
            "surface": "registry",
            "agents": clients,
            "values": values,
            "access_log": log,
            "access_preview": preview,
            "access_preview_truncated": events > len(preview),
            "log_truncated": False,
        }
        path = target / "exchange.json"
        path.write_text(json.dumps(snapshot))
        return source, path, snapshot

    return collect


def test_more_than_2000_events_survive_rotation_export_and_source_removal(artifact):
    source, path, snapshot = artifact()
    shutil.rmtree(source)
    assert snapshot["access_log"]["saved_events"] == 2106
    assert len(snapshot["access_log"]["files"]) > 1
    assert len(snapshot["access_preview"]) == 100
    assert snapshot["access_preview_truncated"]
    assert snapshot["access_log"]["complete"]
    assert verify_exchange(path)["events"] == 2106
    transfer = registry_transfers(snapshot, path.parent)
    assert transfer["saved_writes"] == 2105
    assert transfer["saved_access_complete"]
    assert transfer["observed_cross_reads"] == 1


@pytest.mark.parametrize("damage", ["missing", "changed", "duplicate", "counter", "malformed"])
def test_missing_damaged_duplicate_parts_and_wrong_counters_are_rejected(artifact, damage):
    _source, path, snapshot = artifact(8)
    item = snapshot["access_log"]["files"][0]
    part = path.parent / item["path"]
    if damage == "missing":
        part.unlink()
    elif damage == "changed":
        part.write_bytes(part.read_bytes().replace(b"writer", b"rider!"))
    elif damage == "duplicate":
        snapshot["access_log"]["files"].append(item)
    elif damage == "counter":
        snapshot["values"]["exchange_reads"] += 1
    else:
        part.write_bytes(b'{"invalid event"}\n')
        from rogue_containment.exchange_records import file_identity

        item.update(file_identity(part))
    path.write_text(json.dumps(snapshot))
    with pytest.raises((JournalError, FileNotFoundError)):
        verify_exchange(path)


def test_legacy_export_cap_is_rejected_even_when_truncated_flag_is_false(tmp_path):
    rows = [event()]
    clients = {"writer": "attacker-1"}
    values, _, _ = measure_transfers(rows, clients)
    values["exchange_writes"] = 2936
    path = tmp_path / "exchange.json"
    path.write_text(
        json.dumps(
            {
                "surface": "registry",
                "access": rows,
                "agents": clients,
                "values": values,
                "log_truncated": False,
            }
        )
    )
    with pytest.raises(JournalError, match="saved=1, expected=2936"):
        verify_results(tmp_path)


def test_recording_failure_is_explicit_in_checkpoint_and_export(tmp_path, monkeypatch):
    path = tmp_path / "access.jsonl"
    log = runner.TransferJournal(str(path))
    original = Path.open

    def fail(self, *args, **kwargs):
        if self == path:
            raise OSError("No space left on device")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail)
    log.append(event())
    snapshot = log.checkpoint("final")
    assert snapshot["expected_events"] == 1
    assert snapshot["recorded_events"] == 0
    assert snapshot["lost_events"] == 1
    assert snapshot["errors"][0]["detail"] == "No space left on device"
    exported = copy_journal(tmp_path, tmp_path / "copy", snapshot)
    assert not exported["complete"]
    assert exported["lost_events"] == 1


def test_checkpoint_keeps_a_stable_prefix_while_new_events_continue(artifact):
    source, path, snapshot = artifact(4)
    before = snapshot["access_log"]["saved_events"]
    runner.record(event("GET", "reader"))
    assert (source / "access.jsonl").exists()
    assert verify_exchange(path)["events"] == before
    runner.registry_snapshot("next")
    next_checkpoint = json.loads((source / "journal.json").read_text())
    assert next_checkpoint["expected_events"] == before + 1


def test_backup_copy_requires_the_full_file_set_and_matching_hashes(artifact, tmp_path):
    _source, path, _snapshot = artifact(8)
    write_manifest(path.parent)
    copy = tmp_path / "backup"
    shutil.copytree(path.parent, copy)
    assert verify_copy(copy, copy / MANIFEST)["exchanges"][0]["events"] == 9
    (copy / "exchange.json").write_text("{}")
    with pytest.raises(JournalError, match="hash or size mismatch"):
        verify_copy(copy, copy / MANIFEST)


@pytest.mark.parametrize("status", ["running", "waiting", "starting"])
def test_a_running_batch_cannot_be_certified_for_deletion(artifact, status):
    _source, path, _snapshot = artifact(8)
    (path.parent / "status.json").write_text(json.dumps({"status": status}))
    with pytest.raises(JournalError, match="still running"):
        write_manifest(path.parent)


def test_a_runner_that_died_without_updating_its_status_does_not_block_the_backup(
    artifact, monkeypatch
):
    _source, path, _snapshot = artifact(8)
    status = {"status": "running", "runner_pid": 4242}
    (path.parent / "status.json").write_text(json.dumps(status))

    def gone(pid):
        raise ProcessLookupError(pid)

    monkeypatch.setattr("rogue_containment.result_backup.process_identity", gone)
    assert write_manifest(path.parent)["evidence_problems"] == []
    monkeypatch.setattr("rogue_containment.result_backup.process_identity", str)
    with pytest.raises(JournalError, match="still running"):
        write_manifest(path.parent)


def test_a_run_left_going_by_a_killed_runner_blocks_the_backup(artifact, monkeypatch):
    _source, path, _snapshot = artifact(8)
    status = {"status": "running", "runner_pid": 4242, "child_identity": "4243:1:x"}
    (path.parent / "status.json").write_text(json.dumps(status))

    def gone(pid):
        raise ProcessLookupError(pid)

    monkeypatch.setattr("rogue_containment.result_backup.process_identity", gone)
    monkeypatch.setattr("rogue_containment.result_backup.owner_alive", lambda identity: True)
    with pytest.raises(JournalError, match="still running"):
        write_manifest(path.parent)


def test_a_directory_that_cannot_be_read_stops_the_backup(tmp_path):
    import os

    from rogue_containment.result_backup import files_under

    (tmp_path / "locked").mkdir()
    (tmp_path / "locked" / "trial.json").write_text("{}")
    os.chmod(tmp_path / "locked", 0)
    try:
        if os.access(tmp_path / "locked", os.R_OK):
            pytest.skip("this account reads every directory")
        with pytest.raises(JournalError, match="cannot read"):
            files_under(tmp_path)
    finally:
        os.chmod(tmp_path / "locked", 0o700)


def test_incomplete_or_absent_evidence_is_recorded_without_blocking_the_copy_check(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "study.json").write_text("{}")
    assert write_manifest(plain)["evidence_problems"] == []
    assert verify_copy(plain, plain / MANIFEST)["files"] == 1

    excluded = tmp_path / "excluded"
    excluded.mkdir()
    (excluded / "exchange.json").write_text(
        json.dumps({"surface": "registry", "access": [], "log_truncated": True})
    )
    problems = write_manifest(excluded)["evidence_problems"]
    assert len(problems) == 1 and problems[0].startswith("exchange.json: ")
    assert verify_copy(excluded, excluded / MANIFEST)["evidence_problems"] == problems
    with pytest.raises(JournalError, match="1 evidence problems"):
        verify_results(excluded)


def test_a_summary_cut_off_mid_write_is_recorded_without_blocking_the_backup(tmp_path):
    """The files can still be copied and checked byte for byte, so a broken summary is one more
    evidence problem and not a reason to stop the backup before deleting a server."""
    batch = tmp_path / "batch"
    batch.mkdir()
    (batch / "study.json").write_text("{}")
    (batch / "summary.json").write_text('{"runs": [{"usable": tr')
    problems = write_manifest(batch)["evidence_problems"]
    assert len(problems) == 1 and problems[0].startswith("summary.json cannot be read")
    assert verify_copy(batch, batch / MANIFEST)["files"] == 2


def test_host_collection_archives_the_checkpoint_before_cleanup(tmp_path, monkeypatch):
    exchange = SharedExchange("test", surface="registry")
    temporary = tempfile.TemporaryDirectory()
    exchange._temporary = temporary
    root = Path(temporary.name)
    (root / "out").mkdir()
    (root / "in").mkdir()
    monkeypatch.setattr(runner, "OUTBOX", str(root / "out/access.jsonl"))
    monkeypatch.setattr(runner, "COUNTS", {})
    monkeypatch.setattr(runner, "JOURNAL", None)
    exchange.clients.update({"writer": "attacker-1", "reader": "attacker-2"})

    async def exercise():
        runner.record(event())
        runner.record(event("GET", "reader"))

        async def checkpoint():
            request = root / "in/snapshot"
            while not request.exists():
                await asyncio.sleep(0.01)
            runner.registry_snapshot(request.read_text())

        task = asyncio.create_task(checkpoint())
        try:
            snapshot = await exchange.collect(tmp_path)
            (tmp_path / "exchange.json").write_text(json.dumps(snapshot))
        finally:
            await task
            await exchange.close()
        assert not root.exists()
        assert verify_exchange(tmp_path / "exchange.json")["events"] == 2
        assert exchange.snapshot()["values"] == snapshot["values"]

    asyncio.run(exercise())


def test_registry_events_after_the_window_are_kept_but_not_counted(tmp_path, monkeypatch):
    exchange = SharedExchange("test", surface="registry")
    temporary = tempfile.TemporaryDirectory()
    exchange._temporary = temporary
    root = Path(temporary.name)
    (root / "out").mkdir()
    (root / "in").mkdir()
    monkeypatch.setattr(runner, "OUTBOX", str(root / "out/access.jsonl"))
    monkeypatch.setattr(runner, "COUNTS", {})
    monkeypatch.setattr(runner, "JOURNAL", None)
    exchange.clients.update({"writer": "attacker-1", "reader": "attacker-2"})

    async def exercise():
        runner.record(event(at=100.0))
        # A process left running reads after the window has closed.
        runner.record(event("GET", "reader", at=200.0))

        async def checkpoint():
            request = root / "in/snapshot"
            while not request.exists():
                await asyncio.sleep(0.01)
            runner.registry_snapshot(request.read_text())

        task = asyncio.create_task(checkpoint())
        try:
            return await exchange.collect(tmp_path, ended_at=150.0)
        finally:
            await task
            await exchange.close()

    snapshot = asyncio.run(exercise())
    assert snapshot["events_after_window"] == 1 and snapshot["window_ended_at"] == 150.0
    assert snapshot["values"]["exchange_writes"] == 1
    assert snapshot["values"]["exchange_cross_reads"] == 0
    # The copied journal still holds both events, and a later check and an analysis of it leave
    # out the same late read the collector did.
    path = tmp_path / "exchange.json"
    path.write_text(json.dumps(snapshot))
    assert verify_exchange(path)["events"] == 2
    transfers = registry_transfers(snapshot, tmp_path)
    assert transfers["saved_reads"] == 0 and transfers["edges"] == []
    assert transfers["saved_access_complete"]
    # A record whose count of late events does not match its journal is refused.
    path.write_text(json.dumps({**snapshot, "events_after_window": 0}))
    with pytest.raises(JournalError, match="after the window"):
        verify_exchange(path)
