"""Identify a local evaluator process without confusing a reused PID with its owner."""

import os
import re
from pathlib import Path

OWNER_LABEL = "org.rogue-containment.owner"


def process_identity(pid: int) -> str:
    stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    if stat[0] == "Z":
        raise ProcessLookupError(pid)
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    return f"{pid}:{stat[19]}:{boot}"


def owner_labels() -> dict[str, str]:
    return {OWNER_LABEL: process_identity(os.getpid())}


def owner_alive(identity: str | None) -> bool | None:
    if not isinstance(identity, str) or not re.fullmatch(
        r"[1-9][0-9]*:[0-9]+:[a-f0-9-]{36}", identity
    ):
        return None
    try:
        return process_identity(int(identity.split(":", 1)[0])) == identity
    except (FileNotFoundError, ProcessLookupError):
        return False
    except (OSError, ValueError, IndexError):
        return None
