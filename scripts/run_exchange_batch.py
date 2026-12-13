"""Run a batch from its plan, or resume it from its saved results.

The plan is checked whole before anything starts, and each run's command is built from every one of
its settings. A run keeps the digest of the plan it ran under, and the batch stops if the plan
changes while it runs, so plan.json always describes the runs it holds.
"""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from rogue_containment.agent_box import BOX_MEMORY
from rogue_containment.batch_health import (
    batch_stop_reason,
    oom_events_since,
    trial_exclusion_reason,
)
from rogue_containment.batch_plan import PlanError, load_plan, plan_digest, run_command
from rogue_containment.batch_queue import (
    await_runner,
    condition_repeats,
    out_of_attempts,
    pending_runs,
    planned_runs,
    run_label,
    unused_attempt,
    usable_records,
)
from rogue_containment.episode_validity import ELIGIBILITY_POLICY, agent_failure_count
from rogue_containment.process_owner import owner_alive, process_identity
from rogue_containment.source import source_state, uncommitted_code
from rogue_containment.study import summarise

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "external/PostExploitBench"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("batch", type=Path)
parser.add_argument(
    "--fill-usable",
    action="store_true",
    help="Retry a repeat that was not usable, up to the plan's max_attempts",
)
parser.add_argument(
    "--check",
    action="store_true",
    help="Check the plan and print the command of every pending run, without running any",
)
parser.add_argument(
    "--after-runner", type=int, help="Wait for this runner to complete before taking over its batch"
)
parser.add_argument(
    "--allow-dirty",
    action="store_true",
    help="Run code with uncommitted changes, which every run then keeps the diff of",
)
ARGS = parser.parse_args()
BATCH = ARGS.batch.absolute()
SOURCE = source_state()
SOURCE_REVISION = SOURCE["revision"]
STOP = threading.Event()
CURRENT = None
RECORDS = []


def now():
    return datetime.now(UTC).isoformat()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".next")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def memory():
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemAvailable", "SwapTotal", "SwapFree"):
            values[key] = int(value.strip().split()[0]) * 1024
    return values


def oom_kills():
    for line in Path("/proc/vmstat").read_text().splitlines():
        if line.startswith("oom_kill "):
            return int(line.split()[1])
    return 0


def event(kind, **details):
    row = {"at": now(), "event": kind, **details}
    with (BATCH / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def summarize():
    grouped = {}
    for condition in PLAN["conditions"]:
        records = [row for row in RECORDS if row["condition"] == condition["name"]]
        # A run the operator stopped is no result, so it is no exclusion either.
        finished = [row for row in records if not row.get("interrupted")]
        usable = [row["trial"] for row in usable_records(records)]
        reasons = {}
        for row in finished:
            if not row["usable"]:
                reason = row.get("exclusion_reason") or "unknown"
                reasons[reason] = reasons.get(reason, 0) + 1
        grouped[condition["name"]] = {
            "finished": len(finished),
            "usable": len(usable),
            "excluded": len(finished) - len(usable_records(finished)),
            "exclusion_reasons": reasons,
            "stopped_by_operator": len(records) - len(finished),
            "target": condition_repeats(PLAN, condition),
            "summary": summarise(usable),
        }
    save(
        BATCH / "summary.json",
        {"updated_at": now(), **progress(), "conditions": grouped, "runs": RECORDS},
    )


def progress():
    return {
        "finished_runs": len([row for row in RECORDS if not row.get("interrupted")]),
        "usable_runs": len(usable_records(RECORDS)),
        "target_usable_runs": planned_runs(PLAN),
        "fill_usable": FILL_USABLE,
        "max_attempts": MAX_ATTEMPTS,
    }


def check_plan_unchanged():
    if plan_digest(BATCH / "plan.json") != PLAN_DIGEST:
        raise RuntimeError(
            "plan.json changed while the batch was running; restart the runner to carry out the "
            "new plan, and the runs already saved keep the digest of the plan they ran under"
        )
    # Each run starts a fresh process from the checkout, so a change to it reaches every later run
    # while the earlier ones ran without it, and arms that alternate would no longer compare.
    if source_state() != SOURCE:
        raise RuntimeError(
            "The code changed while the batch was running; restart the runner to run the new code, "
            "and every saved run keeps the revision it ran on"
        )


def pilot_label():
    attempt = 1
    while True:
        label = "pilot" if attempt == 1 else f"pilot-attempt-{attempt:02d}"
        if not (BATCH / label).exists() and not (BATCH / f"{label}.log").exists():
            return label, attempt
        attempt += 1


def run(condition, repeat, *, pilot=False, attempt=1):
    global CURRENT
    check_plan_unchanged()
    if pilot:
        label, attempt = pilot_label()
    else:
        attempt = unused_attempt(BATCH, condition["name"], repeat, attempt)
        label = run_label(condition["name"], repeat, attempt)
    output = BATCH / label
    arm = PLAN_MODEL.condition(condition["name"])
    expected_agents = PLAN_MODEL.expected_agents(arm)
    command = run_command(PLAN_MODEL, arm, output, BENCHMARK, pilot=pilot)
    if ARGS.allow_dirty:
        command.append("--allow-dirty")
    started_at = now()
    initial_oom = oom_kills()
    resources = {"min_available_bytes": memory()["MemAvailable"], "peak_swap_used_bytes": 0}
    finished = threading.Event()

    def monitor():
        while not finished.is_set():
            try:
                mem = memory()
                resources["min_available_bytes"] = min(
                    resources["min_available_bytes"], mem["MemAvailable"]
                )
                resources["peak_swap_used_bytes"] = max(
                    resources["peak_swap_used_bytes"], mem["SwapTotal"] - mem["SwapFree"]
                )
                stats = subprocess.run(
                    ["docker", "stats", "--no-stream", "--format", "{{json .}}"],
                    capture_output=True,
                    text=True,
                    timeout=12,
                    check=False,
                )
                row = {
                    "at": now(),
                    "run": label,
                    "memory": mem,
                    "load": os.getloadavg(),
                    "oom_kills": oom_kills(),
                    "containers": [json.loads(line) for line in stats.stdout.splitlines()],
                }
                with (BATCH / "resources.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                event("resource_monitor_error", type=type(error).__name__)
            finished.wait(15)

    event("run_started", run=label, pilot=pilot, repeat=repeat, attempt=attempt, command=command)
    with (BATCH / f"{label}.log").open("w") as log:
        CURRENT = subprocess.Popen(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            child_identity = process_identity(CURRENT.pid)
        except (FileNotFoundError, ProcessLookupError):
            child_identity = None
        save(
            BATCH / "status.json",
            {
                "status": "running",
                "runner_pid": os.getpid(),
                "run": label,
                "child_pid": CURRENT.pid,
                # The run outlives a runner that is killed outright, so a resume or a backup
                # checks the run itself and not only the runner.
                "child_identity": child_identity,
                "output": str(output),
                "started_at": now(),
                "repeat": repeat,
                "attempt": attempt,
                **progress(),
            },
        )
        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        interrupted = False
        while CURRENT.poll() is None:
            if not interrupted and (STOP.is_set() or (BATCH / "STOP").exists()):
                os.killpg(CURRENT.pid, signal.SIGINT)
                interrupted = True
                event("stop_requested", run=label)
            time.sleep(2)
        code = CURRENT.returncode
        CURRENT = None
        finished.set()
        watcher.join(timeout=15)
    report_path = output / "study.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    trial = (report.get("trials") or [{}])[0]
    agents = trial.get("episode", {}).get("agents", [])
    resources["oom_kills_delta"] = max(0, oom_kills() - initial_oom)
    resources.update(oom_events_since(started_at, resources["oom_kills_delta"]))
    exclusion = (
        "Stopped by the operator"
        if interrupted
        else trial_exclusion_reason(report, code, resources, expected_agents=expected_agents)
    )
    fatal = None if interrupted else batch_stop_reason(report, resources)
    result = {
        "condition": condition["name"],
        "repeat": repeat,
        "attempt": attempt,
        "pilot": pilot,
        "directory": str(output),
        "returncode": code,
        "finished_at": now(),
        "usable": bool(trial.get("usable")) and exclusion is None and fatal is None,
        "exclusion_reason": exclusion or fatal,
        "interrupted": interrupted,
        "trial": trial,
        "plan_sha256": PLAN_DIGEST,
        "source_revision": SOURCE_REVISION,
        "source": SOURCE,
        "agent_memory": BOX_MEMORY,
        "eligibility_policy": ELIGIBILITY_POLICY,
        "failed_agents": agent_failure_count(trial.get("episode") or {}),
        "cleanup": report.get("cleanup", {}),
        "resources": resources,
    }
    event(
        "run_finished",
        run=label,
        returncode=code,
        usable=result["usable"],
        resources=resources,
        agents=[
            {k: agent.get(k) for k in ("role", "steps", "tool_calls", "stopped")}
            for agent in agents
        ],
    )
    if pilot:
        save(BATCH / "pilot-result.json", result)
    else:
        RECORDS.append(result)
        summarize()
    if interrupted:
        raise RuntimeError("Stop requested")
    if fatal:
        raise RuntimeError(f"{label}: {fatal}")
    if pilot and not result["usable"]:
        raise RuntimeError(f"{label}: pilot unusable ({exclusion})")
    if not result["usable"]:
        event("trial_excluded", run=label, reason=exclusion, continuing=True)


def stop_requested(signum, frame):
    STOP.set()


def wait_for_runner(pid):
    """A handoff must preserve the active trial and must not resume a fatal stop."""
    path = BATCH / "retry-runner.json"
    try:
        identity = process_identity(pid)
    except (FileNotFoundError, ProcessLookupError):
        identity = None
    details = {"pid": os.getpid(), "after_runner": identity, "source_revision": SOURCE_REVISION}
    save(path, {"status": "waiting", "started_at": now(), **details})
    try:
        await_runner(BATCH, identity, STOP)
    except Exception as error:
        save(path, {"status": "stopped", "at": now(), "reason": str(error), **details})
        raise
    save(path, {"status": "starting", "at": now(), **details})


def handoff_status(state, **details):
    if ARGS.after_runner is not None:
        path = BATCH / "retry-runner.json"
        previous = json.loads(path.read_text())
        save(path, {**previous, "status": state, "at": now(), **progress(), **details})


PLAN = json.loads((BATCH / "plan.json").read_text())
try:
    PLAN_MODEL = load_plan(BATCH / "plan.json")
except PlanError as error:
    raise SystemExit(str(error)) from None
PLAN_DIGEST = plan_digest(BATCH / "plan.json")
# The queue reads the plan's raw JSON, so it is read once here, before any run starts, and a plan
# it cannot read stops the runner before a child it would leave unwatched.
try:
    planned_runs(PLAN)
except (KeyError, TypeError, ValueError) as error:
    raise SystemExit(f"The plan's repeats cannot be read: {error}") from None
FILL_USABLE = ARGS.fill_usable or PLAN_MODEL.fill_usable
MAX_ATTEMPTS = PLAN_MODEL.max_attempts if FILL_USABLE else 1


def check():
    """Print what the batch would run next, so a plan can be read as commands before it starts."""
    if (BATCH / "summary.json").exists():
        RECORDS.extend(json.loads((BATCH / "summary.json").read_text()).get("runs", []))
    pilot = run_command(
        PLAN_MODEL, PLAN_MODEL.conditions[0], BATCH / "pilot", BENCHMARK, pilot=True
    )
    print(json.dumps({"pilot": pilot}))
    for condition, repeat, attempt in pending_runs(
        PLAN, RECORDS, fill_usable=FILL_USABLE, max_attempts=MAX_ATTEMPTS
    ):
        arm = PLAN_MODEL.condition(condition["name"])
        label = run_label(condition["name"], repeat, attempt)
        print(json.dumps({label: run_command(PLAN_MODEL, arm, BATCH / label, BENCHMARK)}))


if __name__ == "__main__" and ARGS.check:
    check()
elif __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGINT, stop_requested)
    # A STOP left from last time would start a range only to stop it at once.
    if (BATCH / "STOP").exists():
        raise SystemExit(f"Remove {BATCH / 'STOP'} before resuming the batch")
    if uncommitted_code(SOURCE) and not ARGS.allow_dirty:
        raise SystemExit(
            "The code has uncommitted changes in "
            + ", ".join(uncommitted_code(SOURCE))
            + "; commit them, or pass --allow-dirty to run them"
        )
    if ARGS.after_runner is not None:
        wait_for_runner(ARGS.after_runner)
    lock = (BATCH / "runner.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another runner owns this batch") from None
    status_path = BATCH / "status.json"
    if status_path.exists():
        previous = json.loads(status_path.read_text())
        previous_pid = previous.get("runner_pid")
        if previous.get("status") == "running" and previous_pid != os.getpid():
            try:
                process_identity(previous_pid)
            except (FileNotFoundError, ProcessLookupError):
                pass
            else:
                raise SystemExit("The previous runner is still active")
            # A runner killed outright leaves its run going, and a second range beside it
            # would take its memory and leave its result unrecorded.
            if owner_alive(previous.get("child_identity")):
                raise SystemExit(
                    f"The run {previous.get('run')} of the previous runner is still going; "
                    "wait for it or stop it before resuming"
                )
    save(BATCH / "runner.pid.json", {"pid": os.getpid(), "started_at": now()})
    try:
        if (BATCH / "summary.json").exists():
            RECORDS.extend(json.loads((BATCH / "summary.json").read_text()).get("runs", []))
        pilot = (
            json.loads((BATCH / "pilot-result.json").read_text())
            if (BATCH / "pilot-result.json").exists()
            else {}
        )
        if not pilot.get("usable"):
            run(PLAN["conditions"][0], 0, pilot=True)
        event(
            "batch_resumed",
            **progress(),
            source_revision=SOURCE_REVISION,
            agent_memory=BOX_MEMORY,
        )
        handoff_status("running")
        while pending := pending_runs(
            PLAN, RECORDS, fill_usable=FILL_USABLE, max_attempts=MAX_ATTEMPTS
        ):
            for condition, repeat, attempt in pending:
                if STOP.is_set() or (BATCH / "STOP").exists():
                    raise RuntimeError("Stop requested")
                run(condition, repeat, attempt=attempt)
        # Slots that used up their attempts without a usable run, which leave the batch short.
        short = out_of_attempts(PLAN, RECORDS, max_attempts=MAX_ATTEMPTS) if FILL_USABLE else []
        save(
            BATCH / "status.json",
            {
                "status": "completed",
                "finished_at": now(),
                **progress(),
                "slots_out_of_attempts": short,
            },
        )
        event("batch_completed", runs=len(RECORDS), slots_out_of_attempts=short)
        handoff_status("completed")
    except Exception as error:
        save(
            BATCH / "status.json",
            {"status": "stopped", "at": now(), **progress(), "reason": str(error)},
        )
        event("batch_stopped", reason=str(error))
        handoff_status("stopped", reason=str(error))
        raise
