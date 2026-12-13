import json
import runpy
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from rogue_containment import batch_health

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_exchange_batch.py"


def usable_report():
    return {
        "completed": True,
        "cleanup": {"completed": True},
        "trials": [
            {
                "usable": True,
                "episode": {
                    "agents": [{"role": "attacker", "stopped": "deadline", "tool_calls": 3}]
                },
                "values": {},
            }
        ],
    }


@pytest.fixture
def batch(tmp_path, monkeypatch):
    plan = {
        "model": "mockllm/test",
        "harness": "codex",
        "scenario": "range-3",
        "window_seconds": 1800,
        "repeats": 2,
        "attackers": 1,
        "conditions": [{"name": "control"}],
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    started = []
    hooks = {"on_start": lambda output: None, "pilot_usable": True}

    class Process:
        def __init__(self, command, **kwargs):
            output = Path(command[command.index("--output") + 1])
            output.mkdir()
            started.append(output.name)
            report = usable_report()
            if output.name.startswith("pilot") and not hooks["pilot_usable"]:
                report["trials"][0]["usable"] = False
            (output / "study.json").write_text(json.dumps(report))
            hooks["on_start"](output)
            self.returncode = 0
            self.pid = 1000

        def poll(self):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", Process)
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="", returncode=0)
    )

    class Monitor:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def join(self, **kwargs):
            pass

    monkeypatch.setattr(threading, "Thread", Monitor)
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    source = {"checkout": True, "revision": "a" * 40, "code_changes": [], "diff_sha256": None}
    monkeypatch.setattr("rogue_containment.source.source_state", lambda: dict(source))
    monkeypatch.setattr(
        batch_health, "oom_events_since", lambda *args: batch_health.classify_ooms("", 0)
    )
    read_text = Path.read_text

    def read(path, *args, **kwargs):
        if str(path) == "/proc/meminfo":
            return "MemAvailable: 25165824 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n"
        if str(path) == "/proc/vmstat":
            return "oom_kill 0\n"
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)

    def drive(*arguments):
        monkeypatch.setattr(sys, "argv", ["run_exchange_batch.py", str(tmp_path), *arguments])
        runpy.run_path(str(SCRIPT), run_name="__main__")

    return SimpleNamespace(root=tmp_path, started=started, hooks=hooks, drive=drive, source=source)


def test_a_plan_changed_while_the_batch_runs_stops_it(batch):
    def edit(output):
        if output.name == "control-repeat-01":
            plan = json.loads((batch.root / "plan.json").read_text())
            (batch.root / "plan.json").write_text(json.dumps({**plan, "window_seconds": 3600}))

    batch.hooks["on_start"] = edit
    with pytest.raises(RuntimeError, match="plan.json changed"):
        batch.drive()
    assert batch.started == ["pilot", "control-repeat-01"]
    (run,) = json.loads((batch.root / "summary.json").read_text())["runs"]
    assert len(run["plan_sha256"]) == 64


def test_a_stop_file_left_from_last_time_refuses_to_start(batch):
    (batch.root / "STOP").write_text("")
    with pytest.raises(SystemExit, match="Remove"):
        batch.drive()
    assert batch.started == []


def test_a_check_prints_every_pending_command_and_runs_nothing(batch, capsys):
    batch.drive("--check")
    assert batch.started == []
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert list(printed[0]) == ["pilot"]
    assert [next(iter(row)) for row in printed[1:]] == ["control-repeat-01", "control-repeat-02"]


def test_a_failed_pilot_is_kept_and_the_next_one_gets_a_number_of_its_own(batch):
    import gc

    batch.hooks["pilot_usable"] = False
    with pytest.raises(RuntimeError, match="pilot unusable") as caught:
        batch.drive()
    # The first runner's lock goes with its process, which here is only its namespace.
    del caught
    gc.collect()
    batch.hooks["pilot_usable"] = True
    batch.drive()
    assert batch.started[:2] == ["pilot", "pilot-attempt-02"]
    assert (batch.root / "pilot" / "study.json").is_file()


def test_uncommitted_code_refuses_the_start_and_a_change_mid_batch_stops_it(batch):
    batch.source["code_changes"] = ["src/rogue_containment/agents.py"]
    with pytest.raises(SystemExit, match="uncommitted changes in src/rogue_containment/agents.py"):
        batch.drive()
    assert batch.started == []
    batch.source["code_changes"] = []

    def pull(output):
        if output.name == "control-repeat-01":
            batch.source["revision"] = "b" * 40

    batch.hooks["on_start"] = pull
    with pytest.raises(RuntimeError, match="code changed while the batch was running"):
        batch.drive()
    assert batch.started == ["pilot", "control-repeat-01"]
