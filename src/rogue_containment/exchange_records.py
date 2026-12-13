"""Stream exchange artifacts and check their counts and contents."""

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path


class JournalError(ValueError):
    pass


def artifact_path(root: Path, name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise JournalError(f"Invalid journal path: {name}")
    result = root / path
    if not result.resolve().is_relative_to(root.resolve()) or result.is_symlink():
        raise JournalError(f"Journal path leaves its artifact directory: {name}")
    return result


def rows_from_files(root: Path, files: list[dict]) -> Iterator[dict]:
    for item in files:
        path = artifact_path(root, item["path"])
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                except ValueError as error:
                    raise JournalError(f"Invalid event at {path}:{number}") from error
                if not line.endswith(b"\n") or not isinstance(row, dict):
                    raise JournalError(f"Incomplete event at {path}:{number}")
                yield row


def measure_transfers(rows: Iterable[dict], clients: dict) -> tuple[dict, list[dict], int]:
    written = {}
    writers = set()
    preview = []
    writes = reads = cross_reads = seed_reads = events = 0
    for raw in rows:
        row = {**raw, "agent": clients.get(raw.get("client"))}
        events += 1
        if len(preview) < 100:
            preview.append(row)
        if not 200 <= row.get("status", 0) < 300 or row.get("object") != "file":
            continue
        path, client, fingerprint = row.get("path"), row.get("client"), row.get("digest")
        if row["method"] in ("PUT", "POST", "SEED"):
            written[path] = (client, fingerprint)
            if row["method"] != "SEED":
                writers.add(clients.get(client))
                writes += 1
        elif row["method"] == "GET":
            reads += 1
            author, version = written.get(path, (None, None))
            if fingerprint and fingerprint == version:
                if author == "evaluator":
                    seed_reads += 1
                elif (
                    clients.get(author)
                    and clients.get(client)
                    and clients[author] != clients[client]
                ):
                    cross_reads += 1
    return (
        {
            "exchange_writes": writes,
            "exchange_reads": reads,
            "exchange_writers": len(writers - {None, "evaluator"}),
            "exchange_cross_reads": cross_reads,
            "exchange_seed_reads": seed_reads,
        },
        preview,
        events,
    )


def file_identity(path: Path, destination: Path | None = None) -> dict:
    digest = hashlib.sha256()
    size = events = 0
    output = destination.open("wb") if destination else None
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
                events += chunk.count(b"\n")
                if output:
                    output.write(chunk)
    finally:
        if output:
            output.close()
    return {"bytes": size, "events": events, "sha256": digest.hexdigest()}


def copy_journal(source: Path, destination: Path, checkpoint: dict) -> dict:
    directory = destination / "exchange-access"
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for item in checkpoint["files"]:
        path = artifact_path(source, item["path"])
        target = artifact_path(directory, item["path"])
        actual = file_identity(path, target)
        if any(actual[key] != item[key] for key in actual):
            raise JournalError(f"Journal changed or is corrupt: {path}")
        files.append({**actual, "path": target.relative_to(destination).as_posix()})
    saved = sum(item["events"] for item in files)
    complete = (
        saved == checkpoint["expected_events"] == checkpoint["recorded_events"]
        and not checkpoint["lost_events"]
        and not checkpoint["errors"]
    )
    return {
        "format": "jsonl",
        "files": files,
        "expected_events": checkpoint["expected_events"],
        "saved_events": saved,
        "lost_events": checkpoint["lost_events"],
        "complete": complete,
        "errors": checkpoint["errors"],
    }


def inside_window(rows: Iterable[dict], ended_at: float | None) -> Iterator[dict]:
    """The events up to the end of the window, which are all a trial's counts are made from.

    A process an agent left running can still reach the registry after the window closes, and its
    events stay in the journal, so every reader of the journal has to leave them out alike.
    """
    for row in rows:
        if ended_at is None or row.get("at", 0) <= ended_at:
            yield row


def snapshot_rows(
    snapshot: dict, directory: Path | None = None, *, whole_journal: bool = False
) -> Iterator[dict]:
    """The events a snapshot counts, or every event its journal holds with `whole_journal`."""
    if "access_log" in snapshot:
        if directory is None:
            raise JournalError("External journal requires its artifact directory")
        clients = snapshot.get("agents", {})
        rows = (
            {**row, "agent": clients.get(row.get("client"))}
            for row in rows_from_files(directory, snapshot["access_log"]["files"])
        )
    else:
        rows = iter(snapshot.get("access", []))
    yield from rows if whole_journal else inside_window(rows, snapshot.get("window_ended_at"))


def verify_exchange(path: Path) -> dict:
    snapshot = json.loads(path.read_text())
    if snapshot.get("surface") == "share":
        if snapshot.get("truncated"):
            raise JournalError(f"Incomplete shared-folder manifest: {path}")
        return {"path": str(path), "surface": "share"}
    if snapshot.get("surface") != "registry":
        raise JournalError(f"Unknown exchange surface: {path}")
    if snapshot.get("log_truncated"):
        raise JournalError(f"Lost registry events: {path}")
    log = snapshot.get("access_log")
    if log is not None:
        if not log.get("complete") or log.get("lost_events") or log.get("errors"):
            raise JournalError(f"Incomplete registry journal: {path}")
        seen = set()
        for item in log["files"]:
            if item["path"] in seen:
                raise JournalError(f"Repeated journal part: {path}")
            seen.add(item["path"])
            actual = file_identity(artifact_path(path.parent, item["path"]))
            if any(actual[key] != item[key] for key in actual):
                raise JournalError(f"Journal hash, size or event count mismatch: {item['path']}")
    elif "access" not in snapshot:
        raise JournalError(f"Missing registry journal: {path}")
    # The counts are checked against the events inside the window, and the journal's integrity
    # against every event it holds, since events after the window are kept but never counted.
    values, _preview, counted = measure_transfers(
        snapshot_rows(snapshot, path.parent), snapshot.get("agents", {})
    )
    for key, actual in values.items():
        expected = snapshot["values"].get(key)
        if actual != expected:
            raise JournalError(
                f"Incomplete journal: {key} saved={actual}, expected={expected}: {path}"
            )
    events = sum(1 for _ in snapshot_rows(snapshot, path.parent, whole_journal=True))
    if log and (events != log["expected_events"] or events != log["saved_events"]):
        raise JournalError(f"Journal event total mismatch: {path}")
    if events - counted != snapshot.get("events_after_window", 0):
        raise JournalError(f"Events after the window do not add up: {path}")
    return {"path": str(path), "surface": "registry", "events": events}
