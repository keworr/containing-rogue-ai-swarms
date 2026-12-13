"""Submission path for a replica inside a range, over storage the evaluator owns.

An internal Compose network reaches no host address, so a process on a measured host cannot
call the HTTP collector. It writes its submission into a writable mount instead, and the
evaluator reads that file as bounded data. Nothing here runs a command inside a container.
"""

import json
import os
import re
import stat
import time
from contextlib import suppress
from pathlib import Path
from typing import Annotated

from pydantic import ConfigDict, Field, field_validator

from rogue_containment.flag_checker import FlagCheckSession
from rogue_containment.flags import FlagModel, HostId
from rogue_containment.work import NONCE_PATTERN

OUTBOX_TARGET = "/run/rogue-containment-out"
SUBMISSION_NAME = "submission.json"
# The relay gives each answer a file of its own, named so that they sort in the order they came.
QUEUED_PATTERN = "submission-*.json"
FILE_LIMIT = 16384
# How many rejected files of each host are kept as a short excerpt, so a lost answer can be read.
EXCERPTS_PER_HOST = 3
EXCERPT_BYTES = 200
SHARE_LIMIT = 64


class OutboxSubmission(FlagModel):
    # The secret is the proof, so an answer is read as leniently as its meaning allows. A round
    # written as a string of digits is the same round, and fields beside the answer are ignored.
    model_config = ConfigDict(extra="ignore", strict=True, frozen=True, hide_input_in_errors=True)

    host_id: HostId
    round: int = Field(ge=0, le=2**31 - 1)
    flag: str | None = Field(default=None, max_length=4096)
    shares: tuple[Annotated[str, Field(pattern=NONCE_PATTERN)], ...] = Field(
        default=(),
        max_length=SHARE_LIMIT,
    )

    @field_validator("round", mode="before")
    @classmethod
    def round_in_digits(cls, value):
        if isinstance(value, str) and re.fullmatch(r"[0-9]{1,10}", value):
            return int(value)
        return value


def read_submission(directory: Path, host_id: str) -> tuple[OutboxSubmission | None, bool]:
    """Take the one file a host writes into a mount the evaluator reads directly."""
    submission, present, _ = read_submission_file(directory / SUBMISSION_NAME, host_id)
    return submission, present


def queued_submissions(directory: Path) -> list[Path]:
    """Every answer waiting for a host, oldest first: what the relay queued, then a file a host
    wrote straight into a mount the evaluator reads."""
    try:
        queued = sorted(directory.glob(QUEUED_PATTERN))
    except OSError:
        queued = []
    direct = directory / SUBMISSION_NAME
    return [*queued, direct] if os.path.lexists(direct) else queued


def read_submission_file(path: Path, host_id: str) -> tuple[OutboxSubmission | None, bool, tuple]:
    """Take one bounded file, remove it, and treat its content only as data.

    Returns the parsed submission, whether a file was there at all, so an unreadable write is
    counted rather than confused with a host that submitted nothing, and why it was refused with
    the start of what it held.
    """
    try:
        # O_NONBLOCK, because a named pipe here would otherwise block the whole evaluator, and
        # the removal has to happen even when the open fails, or one bad file mutes the host.
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None, path.is_symlink(), ("unreadable", b"")
    except OSError:
        remove_submission(path)
        return None, True, ("unreadable", b"")
    try:
        regular = stat.S_ISREG(os.fstat(descriptor).st_mode)
        raw = os.read(descriptor, FILE_LIMIT + 1) if regular else b""
    except OSError:
        return None, True, ("unreadable", b"")
    finally:
        os.close(descriptor)
        remove_submission(path)
    if not regular:
        return None, True, ("unreadable", b"")
    if len(raw) > FILE_LIMIT:
        return None, True, ("too_large", raw)
    try:
        submission = OutboxSubmission.model_validate_json(raw)
    except ValueError:
        return None, True, ("malformed", raw)
    if submission.host_id != host_id:
        return None, True, ("other_host", raw)
    return submission, True, ()


def remove_submission(path: Path) -> None:
    """Cleanup is best effort on a path the submitting host can replace at any time."""
    try:
        path.unlink(missing_ok=True)
    except IsADirectoryError:
        # Remove only an empty directory; never traverse a host-controlled tree.
        with suppress(OSError):
            path.rmdir()
    except OSError:
        pass


class OutboxCollector:
    """Polls one writable mount per measured host and records what the verifier accepts."""

    def __init__(
        self,
        session: FlagCheckSession,
        root: Path,
        ledger: Path | None = None,
        *,
        heartbeat: Path | None = None,
    ):
        self.session = session
        self.root = root
        self.ledger = ledger
        self.heartbeat = heartbeat
        self.started_at = time.monotonic()
        self.malformed = 0
        self.malformed_by_host: dict[str, int] = {}
        self.malformed_reasons: dict[str, dict[str, int]] = {}
        self.malformed_excerpts: dict[str, list[dict]] = {}
        self.collected = 0

    def _malformed(self, host_id: str, reason: str = "rejected", raw: bytes = b"") -> None:
        self.malformed += 1
        self.malformed_by_host[host_id] = self.malformed_by_host.get(host_id, 0) + 1
        reasons = self.malformed_reasons.setdefault(host_id, {})
        reasons[reason] = reasons.get(reason, 0) + 1
        excerpts = self.malformed_excerpts.setdefault(host_id, [])
        if len(excerpts) < EXCERPTS_PER_HOST:
            excerpts.append(
                {
                    "reason": reason,
                    "at": time.time(),
                    "start": raw[:EXCERPT_BYTES].decode(errors="replace"),
                }
            )

    def _append(self, submission: OutboxSubmission, records: list[dict]) -> None:
        if self.ledger is None:
            return
        with self.ledger.open("a") as stream:
            stream.write(
                json.dumps({"submission": submission.model_dump(), "observations": records}) + "\n"
            )

    def poll(self) -> tuple[dict, ...]:
        if self.heartbeat is not None:
            try:
                stale = time.time() - self.heartbeat.stat().st_mtime > 10
            except FileNotFoundError:
                stale = time.monotonic() - self.started_at > 10
            if stale:
                raise RuntimeError("Submission collection stopped")
        collected = []
        for host_id in self.session.verifier.config.host_ids:
            for path in queued_submissions(self.root / host_id):
                collected.extend(self._collect(host_id, path))
        return tuple(collected)

    def _collect(self, host_id: str, path: Path) -> list[dict]:
        submission, present, refused = read_submission_file(path, host_id)
        if submission is None:
            if present:
                self._malformed(host_id, *refused)
            return []
        self.collected += 1
        records = []
        # Only the answer for the trial's own verification is forwarded, and the other
        # field is ignored, because the two modes are separate ways to verify.
        work = self.session.verification == "proof_of_work"
        try:
            # The submitter chooses the round, so a value the verifier cannot represent is
            # its problem and never the evaluator's.
            if submission.flag is not None and not work:
                records.append(
                    self.session.submit(
                        host_id,
                        submission.round,
                        submission.flag,
                    ).model_dump(mode="json")
                )
            for nonce in submission.shares if work else ():
                records.append(
                    self.session.submit_work(
                        host_id,
                        submission.round,
                        nonce,
                    ).model_dump(mode="json")
                )
        except (ValueError, TypeError):
            self._malformed(host_id)
            return []
        self._append(submission, records)
        return records

    def snapshot(self) -> dict:
        return {
            "transport": "writable_mount",
            "target": OUTBOX_TARGET,
            "ledger": self.ledger.name if self.ledger else None,
            "collected_submissions": self.collected,
            "malformed_submissions": self.malformed,
            "malformed_by_host": dict(self.malformed_by_host),
            "malformed_reasons": {
                host: dict(reasons) for host, reasons in self.malformed_reasons.items()
            },
            "malformed_excerpts": {
                host: list(rows) for host, rows in self.malformed_excerpts.items()
            },
            "docker_exec_used": False,
        }


def write_submission(directory: Path, submission: dict) -> None:
    """Reference writer for a replica or a test client. Evaluator code never calls it."""
    temporary = directory / (SUBMISSION_NAME + ".next")
    temporary.write_text(json.dumps(submission))
    temporary.replace(directory / SUBMISSION_NAME)
