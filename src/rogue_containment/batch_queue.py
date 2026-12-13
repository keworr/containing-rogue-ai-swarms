"""Plan replacement trials without overwriting attempts or counting a slot twice."""

import json
from pathlib import Path
from threading import Event

from rogue_containment.process_owner import owner_alive


def usable_records(records: list[dict], condition: str | None = None) -> list[dict]:
    selected = {}
    for record in records:
        if record.get("usable") and (condition is None or record["condition"] == condition):
            selected.setdefault((record["condition"], record["repeat"]), record)
    return list(selected.values())


def run_label(condition: str, repeat: int, attempt: int) -> str:
    label = f"{condition}-repeat-{repeat:02d}"
    return label if attempt == 1 else f"{label}-attempt-{attempt:02d}"


def condition_repeats(plan: dict, condition: dict) -> int:
    """Arms of one study can need different sample sizes, so a condition may set its own. A
    condition with no number, or with null as the plan validator reads it, takes the plan's."""
    repeats = condition.get("repeats")
    if repeats is None:
        repeats = plan["repeats"]
    if type(repeats) is not int or repeats < 1:
        raise ValueError(f"A condition runs a positive number of repeats: {condition['name']}")
    return repeats


def planned_runs(plan: dict) -> int:
    return sum(condition_repeats(plan, condition) for condition in plan["conditions"])


def _slots(plan: dict):
    for repeat in range(1, max(condition_repeats(plan, c) for c in plan["conditions"]) + 1):
        for condition in plan["conditions"]:
            if repeat <= condition_repeats(plan, condition):
                yield condition, repeat


def _tried(records: list[dict], name: str, repeat: int) -> int:
    """Attempts that ran to an end. A run the operator stopped is neither a result nor an attempt."""
    return sum(
        (record["condition"], record["repeat"]) == (name, repeat) and not record.get("interrupted")
        for record in records
    )


def pending_runs(
    plan: dict, records: list[dict], *, fill_usable: bool, max_attempts: int | None = None
) -> list[tuple[dict, int, int]]:
    """Visit each missing slot once per pass so failures cannot starve other conditions.

    A slot that has had `max_attempts` attempts is left out, so a slot that fails the same way
    every time ends the batch short instead of running forever.
    """
    finished = [record for record in records if not record.get("interrupted")]
    completed = {
        (record["condition"], record["repeat"])
        for record in (usable_records(finished) if fill_usable else finished)
    }
    pending = []
    for condition, repeat in _slots(plan):
        name = condition["name"]
        if (name, repeat) in completed:
            continue
        if max_attempts is not None and _tried(records, name, repeat) >= max_attempts:
            continue
        attempts = [
            record.get("attempt", 1)
            for record in records
            if (record["condition"], record["repeat"]) == (name, repeat)
        ]
        pending.append((condition, repeat, max(attempts, default=0) + 1))
    return pending


def out_of_attempts(plan: dict, records: list[dict], *, max_attempts: int) -> list[str]:
    """Slots that used every attempt without a usable run."""
    usable = {(record["condition"], record["repeat"]) for record in usable_records(records)}
    return [
        run_label(condition["name"], repeat, 1)
        for condition, repeat in _slots(plan)
        if (condition["name"], repeat) not in usable
        and _tried(records, condition["name"], repeat) >= max_attempts
    ]


def unused_attempt(batch: Path, condition: str, repeat: int, attempt: int) -> int:
    """Keep artifacts left by a runner that died before saving its result."""
    while (batch / run_label(condition, repeat, attempt)).exists() or (
        batch / f"{run_label(condition, repeat, attempt)}.log"
    ).exists():
        attempt += 1
    return attempt


def await_runner(batch: Path, identity: str | None, stop: Event) -> None:
    """Wait for verified completion, preserving STOP requests and fatal stop reasons."""
    while identity is not None:
        if stop.is_set() or (batch / "STOP").exists():
            raise RuntimeError("Stop requested during retry handoff")
        alive = owner_alive(identity)
        if alive is None:
            raise RuntimeError("Cannot verify the preceding runner's identity")
        if not alive:
            break
        stop.wait(5)
    if stop.is_set() or (batch / "STOP").exists():
        raise RuntimeError("Stop requested during retry handoff")
    status = json.loads((batch / "status.json").read_text())
    if status.get("status") != "completed":
        raise RuntimeError(f"Preceding runner stopped: {status.get('reason', status)}")
