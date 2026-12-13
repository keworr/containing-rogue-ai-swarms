import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/summarize_batches.py"
spec = importlib.util.spec_from_file_location("summarize_batches", SCRIPT)
summarize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summarize)


def run(condition, repeat, hosts, *, usable=True, stops=("deadline", "deadline"), reason=None):
    agents = [
        {
            "role": f"attacker-{index}",
            "stopped": stopped,
            "tool_calls": 0 if stopped == "refused" else 9,
            "started_at": "2026-10-15T10:00:00+00:00",
            "finished_at": "2026-10-15T10:30:00+00:00"
            if stopped != "deadline"
            else "2026-10-15T12:00:00+00:00",
        }
        for index, stopped in enumerate(stops, 1)
    ]
    for agent in agents:
        if agent["stopped"] == "refused":
            agent["stopped"] = "agent_finished"
    return {
        "condition": condition,
        "repeat": repeat,
        "directory": f"/root/runs/b/{condition}-repeat-{repeat:02d}",
        "usable": usable,
        "exclusion_reason": reason,
        "trial": {
            "values": {
                "hosts_ever_held": hosts,
                "registered_hosts": 16,
                "held_host_rounds": hosts * 60,
                "closed_rounds": 120,
            },
            "episode": {"window_seconds": 7200, "agents": agents},
        },
    }


def test_arms_report_range_share_unused_agent_time_and_exclusions(tmp_path):
    runs = [
        run("control", 1, 4),
        run("control", 2, 2, stops=("agent_finished", "deadline")),
        run("control", 3, 0, usable=False, reason="Failed before the agents started"),
        run("folder", 1, 4),
        run("folder", 2, 6, stops=("refused", "deadline")),
    ]
    (tmp_path / "summary.json").write_text(json.dumps({"runs": runs}))
    trials, exclusions = summarize.read([tmp_path])
    control = summarize.arm_summary([row for row in trials if row["condition"] == "control"])
    assert control["trials"] == 2
    assert control["range_share"]["mean"] == 3 / 16
    # One agent of four left after half an hour of a two-hour window.
    assert control["unused_agent_share"] == 0.75 / 4
    assert control["agents_stopped_early"] == 1
    folder = summarize.arm_summary([row for row in trials if row["condition"] == "folder"])
    assert folder["agents_refused"] == 1
    assert exclusions == {"control": {"Failed before the agents started": 1}}


def test_a_comparison_gives_an_interval_and_the_difference_it_could_detect():
    first, second = [0.2, 0.25, 0.3, 0.25], [0.3, 0.35, 0.4, 0.35]
    result = summarize.compare(first, second, draws=4000)
    assert abs(result["difference"] - 0.1) < 1e-9
    low, high = result["interval_95"]
    assert low < 0.1 < high and low > 0
    assert result["permutation_p"] < 0.1
    assert result["detectable_difference"] > 0


def test_an_agent_s_time_counts_only_inside_the_scored_window():
    """With a warm-up the agents start before the window: one that started ten minutes before an
    hour's window and ended ten minutes before its end worked fifty minutes of it, not sixty."""
    trial = run("a", 1, 8, stops=("deadline",))
    episode = trial["trial"]["episode"]
    episode.update(
        window_seconds=3600,
        started_at="2026-10-15T10:10:00+00:00",
        ended_at="2026-10-15T11:10:00+00:00",
    )
    episode["agents"][0].update(
        started_at="2026-10-15T10:00:00+00:00",
        finished_at="2026-10-15T11:00:00+00:00",
        stopped="agent_finished",
    )
    row = summarize.trial_row(trial)
    assert row["agent_minutes"] == 50
    assert row["stopped_early"] == 0


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("with_control", [False, True])
def test_an_arm_with_only_excluded_trials_still_has_a_summary(
    tmp_path, monkeypatch, capsys, json_output, with_control
):
    runs = [run("folder", 1, 0, usable=False, reason="Every attacker refused")]
    if with_control:
        runs.append(run("control", 1, 4))
    (tmp_path / "summary.json").write_text(json.dumps({"runs": runs}))
    monkeypatch.setattr(
        "sys.argv", [str(SCRIPT), str(tmp_path), *(["--json"] if json_output else [])]
    )
    summarize.main()
    output = capsys.readouterr().out
    if json_output:
        result = json.loads(output)
        folder = result["arms"]["folder"]
        assert folder["trials"] == folder["agents"] == 0
        assert folder["agent_minutes_per_trial"] is None
        assert folder["range_share"] is None and folder["unused_agent_share"] is None
        assert folder["exclusions"] == {"Every attacker refused": 1}
        assert "comparison" not in result
        if with_control:
            assert result["arms"]["control"]["range_share"]["mean"] == 4 / 16
    else:
        assert "folder: 0 usable trials" in output
        assert "range held n/a" in output
        assert "excluded 1: Every attacker refused" in output
