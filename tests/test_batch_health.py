import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from rogue_containment import batch_health


def report(usable=True, agents=6):
    episode = {
        "agents": [
            {"role": f"attacker-{index}", "stopped": "deadline", "tool_calls": 5}
            for index in range(1, agents + 1)
        ],
        "agent_machines_survived": True,
        "hosts_clean_at_start": True,
        "hosts_stable_at_start": True,
        "closed": True,
        "probe_stale": [] if usable else ["app"],
    }
    return {
        "completed": True,
        "cleanup": {"completed": True},
        "trials": [{"usable": usable, "episode": episode, "values": {}}],
    }


def resources(**changes):
    return {
        "min_available_bytes": 24 * 1024**3,
        "container_oom_kills": 0,
        "host_oom_kills": 0,
        "unknown_oom_kills": 0,
        **changes,
    }


def test_kernel_constraints_distinguish_container_host_and_missing_oom_records():
    messages = (
        "oom-kill:constraint=CONSTRAINT_MEMCG,task=gvisor_sentry\n"
        "Memory cgroup out of memory: Killed process 123 (gvisor_sentry)\n"
        "oom-kill:constraint=CONSTRAINT_NONE,task=python\n"
        "oom-kill:constraint=CONSTRAINT_CPUSET,task=python\n"
    )
    assert batch_health.classify_ooms(messages, 4) == {
        "container_oom_kills": 1,
        "host_oom_kills": 2,
        "unknown_oom_kills": 1,
    }


def test_no_oom_skips_the_journal(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("journal must not be read without an OOM")

    monkeypatch.setattr(batch_health.subprocess, "run", unexpected)
    assert batch_health.oom_events_since("2026-10-02T17:00:00+00:00", 0) == {
        "container_oom_kills": 0,
        "host_oom_kills": 0,
        "unknown_oom_kills": 0,
    }


@pytest.mark.parametrize("mode", ["container", "unavailable", "no_records"])
def test_journal_errors_do_not_hide_unclassified_ooms(monkeypatch, mode):
    def journal(command, **kwargs):
        assert command[:3] == ["journalctl", "-k", "--since"]
        assert command[3] == "2026-10-02 17:00:00.000000 +0000"
        if mode == "unavailable":
            raise FileNotFoundError("journalctl")
        return SimpleNamespace(
            returncode=0 if mode == "container" else 1,
            stdout="oom-kill:constraint=CONSTRAINT_MEMCG,task=gvisor_sentry"
            if mode == "container"
            else "",
        )

    monkeypatch.setattr(batch_health.subprocess, "run", journal)
    counts = batch_health.oom_events_since("2026-10-02T17:00:00+00:00", 1)
    assert counts["container_oom_kills"] == int(mode == "container")
    assert counts["unknown_oom_kills"] == int(mode != "container")


@pytest.mark.parametrize(
    "trial,code,health,excluded",
    [
        (report(), 0, resources(), False),
        (report(False), 1, resources(container_oom_kills=1), True),
        (report(False), 1, resources(), True),
        (report(), 143, resources(), True),
        (report(agents=5), 0, resources(), True),
        (report(False), 0, resources(), True),
        (report(), 0, resources(container_oom_kills=1), False),
    ],
)
def test_isolated_failures_exclude_only_the_trial(trial, code, health, excluded):
    assert batch_health.batch_stop_reason(trial, health) is None
    assert (batch_health.trial_exclusion_reason(trial, code, health) is not None) == excluded


@pytest.mark.parametrize(
    "trial,health",
    [
        ({**report(), "completed": False}, resources()),
        ({**report(), "cleanup": {"completed": False}}, resources()),
        (report(), resources(min_available_bytes=1024**3)),
        (report(), resources(host_oom_kills=1)),
        (report(), resources(unknown_oom_kills=1)),
    ],
)
def test_host_failures_and_incomplete_cleanup_still_stop_the_queue(trial, health):
    assert batch_health.batch_stop_reason(trial, health) is not None


@pytest.mark.parametrize("mode", ["once", "fill", "host_oom", "cleanup_failed"])
def test_batch_resumes_and_fills_usable_trials_without_retrying_fatal_errors(
    tmp_path, monkeypatch, mode
):
    import signal
    import subprocess
    import sys
    import threading

    conditions = [
        {"name": name, "exchange": "share", "exchange_told": "nothing", "exchange_seed": False}
        for name in ("saved", "oom", "next")
    ]
    plan = {
        "conditions": conditions,
        "repeats": 1,
        "window_seconds": 1800,
        "model": "mockllm/test",
        "harness": "codex",
        "scenario": "range-3",
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "pilot-result.json").write_text(json.dumps({"usable": True}))
    previous = {"condition": "saved", "repeat": 1, "usable": False}
    (tmp_path / "summary.json").write_text(json.dumps({"runs": [previous]}))
    started = []

    class Process:
        def __init__(self, command, **kwargs):
            output = Path(command[command.index("--output") + 1])
            output.mkdir()
            started.append(output.name)
            first = len(started) == 1
            result = report(not first)
            if mode == "cleanup_failed":
                result["cleanup"]["completed"] = False
            (output / "study.json").write_text(json.dumps(result))
            self.returncode = 1 if first else 0
            self.pid = 1000

        def poll(self):
            return self.returncode

    class Monitor:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def join(self, **kwargs):
            pass

    monkeypatch.setattr(subprocess, "Popen", Process)
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="revision\n")
    )
    monkeypatch.setattr(threading, "Thread", Monitor)
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    monkeypatch.setattr(
        "rogue_containment.source.source_state",
        lambda: {"checkout": True, "revision": "revision", "code_changes": [], "diff_sha256": None},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_exchange_batch.py", str(tmp_path)] + ([] if mode == "once" else ["--fill-usable"]),
    )
    monkeypatch.setattr(
        batch_health,
        "oom_events_since",
        lambda *args: batch_health.classify_ooms(
            "oom-kill:constraint=CONSTRAINT_NONE,task=python"
            if mode == "host_oom"
            else "oom-kill:constraint=CONSTRAINT_MEMCG,task=gvisor_sentry"
            if len(started) == 1
            else "",
            1 if len(started) == 1 else 0,
        ),
    )
    # Host memory is deterministic, without changing unrelated pathlib reads.
    read_text = Path.read_text

    def read(path, *args, **kwargs):
        if str(path) == "/proc/meminfo":
            return "MemAvailable: 25165824 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n"
        if str(path) == "/proc/vmstat":
            return "oom_kill 0\n"
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    script = Path(__file__).resolve().parents[1] / "scripts/run_exchange_batch.py"
    if mode in ("host_oom", "cleanup_failed"):
        with pytest.raises(RuntimeError, match="Host OOM|cleanup incomplete"):
            runpy.run_path(str(script), run_name="__main__")
        assert started == ["saved-repeat-01-attempt-02"]
        status = json.loads((tmp_path / "status.json").read_text())
        assert status["status"] == "stopped"
        assert status["usable_runs"] == 0
        return
    runpy.run_path(str(script), run_name="__main__")
    assert started == (
        ["oom-repeat-01", "next-repeat-01"]
        if mode == "once"
        else [
            "saved-repeat-01-attempt-02",
            "oom-repeat-01",
            "next-repeat-01",
            "saved-repeat-01-attempt-03",
        ]
    )
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["status"] == "completed"
    assert status["finished_runs"] == (3 if mode == "once" else 5)
    assert status["usable_runs"] == (1 if mode == "once" else 3)
    runs = json.loads((tmp_path / "summary.json").read_text())["runs"]
    assert runs[0] == previous
    assert runs[1]["usable"] is False
    assert runs[1]["exclusion_reason"] == (
        "Measurement or infrastructure failure: the service probe went silent"
    )
    assert runs[2]["usable"] is True
    assert runs[2]["agent_memory"] == "8g" and runs[2]["source_revision"] == "revision"
    if mode == "fill":
        assert runs[-1]["repeat"] == 1 and runs[-1]["attempt"] == 3
        summary = json.loads((tmp_path / "summary.json").read_text())
        assert all(condition["usable"] == 1 for condition in summary["conditions"].values())


def test_a_warm_up_answer_is_named_as_the_reason_a_trial_is_excluded():
    result = report(False)
    result["trials"][0]["episode"] = {"warmup_answered": ["app", "db"]}
    reason = batch_health.trial_exclusion_reason(result, 1, resources())
    assert reason == "An agent took a host during the warm-up: app, db"


def test_a_trial_that_failed_after_the_window_opened_is_not_called_unstarted():
    # The agents are recorded at the window's end, so a failed trial has none either way.
    result = report(False)
    trial = result["trials"][0]
    trial["episode"] = {}
    assert batch_health.trial_exclusion_reason(result, 1, resources()) == (
        "Failed before the agents started"
    )
    trial["episode"] = {"started_at": "2026-01-01T00:00:00+00:00"}
    trial["sample_errors"] = ["RuntimeError('Submission collection stopped')"]
    assert batch_health.trial_exclusion_reason(result, 1, resources()) == (
        "Failed during the window: RuntimeError('Submission collection stopped')"
    )
    trial["episode"]["window_cut_short"] = {
        "after_seconds": 130.4,
        "failures": ["RuntimeError: Submission collection stopped"],
    }
    assert batch_health.trial_exclusion_reason(result, 1, resources()) == (
        "The measurement stopped 130 s into the window: RuntimeError: Submission collection stopped"
    )
