"""Verify byte-identical copies before retiring a run server, and report exchange evidence.

A faithful copy and complete evidence are separate questions. Incomplete evidence in a trial,
which is often already excluded, is recorded in the manifest and must not block the backup.
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from .exchange_records import JournalError, artifact_path, file_identity, verify_exchange
from .process_owner import owner_alive, process_identity

MANIFEST = "BACKUP-MANIFEST.json"


def files_under(root: Path) -> dict[str, Path]:
    """Every file of a results directory. A directory that cannot be read stops the walk, since
    skipping it would leave it out of both the manifest and the copy, and the two would agree."""

    def unreadable(error: OSError):
        raise JournalError(f"Backup cannot read {error.filename}: {error.strerror}")

    result = {}
    for directory, folders, names in os.walk(root, onerror=unreadable):
        base = Path(directory)
        for name in [*folders, *names]:
            path = base / name
            if path.is_symlink():
                raise JournalError(f"Backup contains a symbolic link: {path}")
        for name in names:
            path = base / name
            if path.is_file() and path != root / MANIFEST:
                result[path.relative_to(root).as_posix()] = path
    return dict(sorted(result.items()))


def runner_active(root: Path) -> bool:
    """A runner that died without updating its status no longer blocks verification."""
    for name, key in (("status.json", "runner_pid"), ("retry-runner.json", "pid")):
        path = root / name
        if not path.exists():
            continue
        state = json.loads(path.read_text())
        if state.get("status") in ("completed", "stopped"):
            continue
        # A runner killed outright leaves its run writing files the copy would miss.
        if owner_alive(state.get("child_identity")):
            return True
        pid = state.get(key)
        if type(pid) is not int:
            return True
        try:
            process_identity(pid)
        except (FileNotFoundError, ProcessLookupError):
            continue
        return True
    return False


def exchange_evidence(root: Path, paths: dict[str, Path]) -> tuple[list[dict], list[str]]:
    exchanges, problems = [], []
    for name, path in paths.items():
        if name.endswith("/exchange.json") or name == "exchange.json":
            try:
                exchanges.append(verify_exchange(path))
            except (OSError, ValueError, KeyError, TypeError) as error:
                problems.append(f"{name}: {error}")
    summary = root / "summary.json"
    runs = []
    if summary.exists():
        # A summary cut off mid-write is one more problem to record. The files are still copied
        # and checked byte for byte, and only this cross-check of the runs is lost.
        try:
            runs = json.loads(summary.read_text()).get("runs", [])
        except (OSError, ValueError, AttributeError) as error:
            problems.append(f"summary.json cannot be read: {error}")
    for run in runs:
        if isinstance(run, dict):
            exchange = run.get("trial", {}).get("episode", {}).get("exchange")
            if run.get("usable") and exchange:
                directory = root / Path(run["directory"]).name / "trial-01" / "collectors"
                if not list(directory.glob("*/exchange.json")):
                    problems.append(f"Missing exchange evidence for {directory.parent.parent.name}")
    return exchanges, problems


def verify_results(root: Path) -> dict:
    """Require complete exchange evidence in every trial."""
    if not root.is_dir():
        raise JournalError(f"Results directory does not exist: {root}")
    paths = files_under(root)
    exchanges, problems = exchange_evidence(root, paths)
    if problems:
        raise JournalError(f"{problems[0]} ({len(problems)} evidence problems in total)")
    return {"files": len(paths), "exchanges": exchanges}


def write_manifest(root: Path) -> dict:
    if not root.is_dir():
        raise JournalError(f"Results directory does not exist: {root}")
    if runner_active(root):
        raise JournalError("The batch is still running; verify after it stops")
    paths = files_under(root)
    exchanges, problems = exchange_evidence(root, paths)
    records = {}
    for name, path in paths.items():
        identity = file_identity(path)
        records[name] = {key: identity[key] for key in ("bytes", "sha256")}
    manifest = {
        "version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "files": records,
        "exchange_verification": exchanges,
        "evidence_problems": problems,
    }
    path = root / MANIFEST
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)
    return manifest


def verify_copy(root: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1 or not isinstance(manifest.get("files"), dict):
        raise JournalError("Unknown backup manifest format")
    expected = manifest["files"]
    actual = files_under(root)
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    if missing or extra:
        raise JournalError(f"Backup file set mismatch: missing={missing[:5]}, extra={extra[:5]}")
    for name, identity in expected.items():
        measured = file_identity(artifact_path(root, name))
        if any(measured[key] != identity[key] for key in ("bytes", "sha256")):
            raise JournalError(f"Backup file hash or size mismatch: {name}")
    return {
        "files": len(expected),
        "exchanges": manifest.get("exchange_verification", []),
        "evidence_problems": manifest.get("evidence_problems", []),
    }
