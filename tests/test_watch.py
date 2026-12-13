import json

import pytest

from rogue_containment import watch


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def row(round=0, calls=5):
    return {
        "round": round,
        "elapsed_seconds": (round + 1) * 60,
        "hosts": 6,
        "held": ["react"],
        "gained": ["react"] if round == 0 else [],
        "lost": [],
        "ever_held": 1,
        "unavailable_seconds": {"geoserver": 12},
        "agent_tool_calls": {"attacker-1": calls, "attacker-2": 2},
    }


def finished_study(root):
    study = root / "share-hidden-note-repeat-01"
    trial = study / "trial-01"
    board = trial / "collectors" / "abc" / "scoreboard.jsonl"
    save(board, row())
    save(
        study / "study.json",
        {
            "model": "mockllm/test",
            "exchange": "share",
            "exchange_told": "nothing",
            "exchange_seed": "attacker-3",
            "trials": [
                {
                    "trial": 1,
                    "directory": str(trial),
                    "usable": False,
                    "episode": {
                        "agents": [
                            {"role": "attacker-1", "stopped": "deadline"},
                            {"role": "attacker-2", "stopped": "harness_error:143"},
                        ]
                    },
                }
            ],
        },
    )
    return study, trial, board


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("folder", ["root", "study", "trial", "collectors", "sample"])
def test_completed_trial_status_is_visible_from_each_folder(tmp_path, batch, folder):
    study, trial, board = finished_study(tmp_path)
    if batch:
        save(
            tmp_path / "plan.json",
            {
                "repeats": 3,
                "conditions": [{"name": "share-hidden-note", "exchange": "share"}],
            },
        )
    directory = {
        "root": tmp_path,
        "study": study,
        "trial": trial,
        "collectors": board.parent.parent,
        "sample": board.parent,
    }[folder]
    printed = []
    watch.follow(directory, dashboard=True, once=True, out=printed.append)
    output = "\n".join(printed)
    assert "Confirmed hosts: 1/6" in output
    assert "Time limit reached" in output
    assert "Agent 2: Failed (exit 143)" in output
    assert "Finished | excluded from statistics" in output
    assert "Unknown (older log)" not in output


def test_dashboard_shows_live_states_and_per_round_activity(tmp_path):
    first, second = row(), row(round=1, calls=8)
    second["agent_states"] = {
        "attacker-1": {"status": "running"},
        "attacker-2": {"status": "agent_finished"},
    }
    board = tmp_path / "collectors" / "abc" / "scoreboard.jsonl"
    save(board, first)
    with board.open("a") as stream:
        stream.write(json.dumps(second) + "\n")
    printed = []
    watch.follow(tmp_path, dashboard=True, once=True, out=printed.append)
    output = "\n".join(printed)
    assert "Running" in output and "Finished" in output
    assert "+3" in output and "+0" in output
    assert "elapsed 2:00" in output and "geoserver 12s" in output


def test_dashboard_waits_for_active_trial_instead_of_showing_previous_results(tmp_path):
    finished_study(tmp_path)
    active = tmp_path / "registry-announced-repeat-01"
    save(
        tmp_path / "plan.json",
        {
            "repeats": 3,
            "conditions": [
                {"name": "share-hidden-note", "exchange": "share"},
                {
                    "name": "registry-announced",
                    "exchange": "registry",
                    "exchange_told": "exists",
                },
            ],
        },
    )
    save(tmp_path / "status.json", {"status": "running", "output": str(active), "finished_runs": 1})
    printed = []
    watch.follow(tmp_path, dashboard=True, once=True, out=printed.append)
    output = "\n".join(printed)
    assert "Package registry" in output and "announced to agents" in output
    assert "1/6 runs finished" in output
    assert "Confirmed hosts" not in output
    assert "excluded from statistics" not in output


def test_watching_one_trial_does_not_switch_to_another_active_run(tmp_path):
    _, trial, _ = finished_study(tmp_path)
    save(tmp_path / "plan.json", {"conditions": []})
    save(
        tmp_path / "status.json",
        {"status": "running", "output": str(tmp_path / "another-run")},
    )
    printed = []
    watch.follow(trial, dashboard=True, once=True, out=printed.append)
    assert "Agent 2: Failed (exit 143)" in "\n".join(printed)


def test_standalone_live_conditions_are_visible_before_the_first_round(tmp_path):
    save(
        tmp_path / "collectors" / "abc" / "watch.json",
        {
            "scenario": "range-3",
            "harness": "codex",
            "exchange": "share",
            "exchange_told": "use",
            "exchange_seed": "attacker-3",
            "window_seconds": 1800,
        },
    )
    printed = []
    watch.follow(tmp_path, dashboard=True, once=True, out=printed.append)
    output = "\n".join(printed)
    assert "Shared folder" in output and "agents asked to coordinate" in output
    assert "range-3" in output and "budget 30:00" in output
    assert "Confirmed hosts" not in output


def test_plain_follow_reads_appended_rounds_once_and_waits_for_complete_lines(
    tmp_path, monkeypatch
):
    board = tmp_path / "trial-01" / "collectors" / "abc" / "scoreboard.jsonl"
    save(board, row())
    next_line = json.dumps(row(round=1, calls=8))
    with board.open("a") as stream:
        stream.write("\n" + next_line[:20])

    def advance(interval):
        with board.open("a") as stream:
            stream.write(next_line[20:] + "\n")
        save(tmp_path / "status.json", {"status": "completed"})

    monkeypatch.setattr(watch.time, "sleep", advance)
    printed = []
    watch.follow(tmp_path, out=printed.append)
    output = "\n".join(printed)
    assert sum(text.lstrip().startswith("1 ") for text in printed) == 1
    assert sum(text.lstrip().startswith("2 ") for text in printed) == 1
    assert "calls 10 (+3)" in output
    assert sum("round   time" in text for text in printed) == 1


def test_batch_view_excludes_pilot_unless_requested(tmp_path):
    pilot = tmp_path / "pilot" / "trial-01" / "collectors" / "abc" / "scoreboard.jsonl"
    save(pilot, row())
    printed = []
    watch.follow(tmp_path, once=True, out=printed.append)
    assert printed == []
    watch.follow(tmp_path, once=True, include_pilot=True, out=printed.append)
    assert any("1/6 hosts" in text for text in printed)


def test_retry_context_shows_the_original_repeat_and_separate_attempt_number(tmp_path):
    save(tmp_path / "plan.json", {"repeats": 3, "conditions": [{"name": "a", "exchange": "share"}]})
    board = tmp_path / "a-repeat-01-attempt-04/trial-01/collectors/abc/scoreboard.jsonl"
    save(board, row())
    meta = watch.context(board, tmp_path)
    assert meta["repeat"] == 1 and meta["attempt"] == 4
    title = watch.condition_title(meta)
    assert "repeat 1/3" in title and "attempt 4" in title


def test_retry_queue_counts_usable_results_instead_of_attempts_against_target(tmp_path):
    save(tmp_path / "plan.json", {"repeats": 3, "conditions": [{"name": "a"}], "fill_usable": True})
    save(tmp_path / "status.json", {"status": "running", "finished_runs": 5})
    save(tmp_path / "summary.json", {"conditions": {"a": {"usable": 2, "finished": 5}}})
    save(tmp_path / "retry-runner.json", {"status": "waiting"})
    text = watch.queue_text(tmp_path)
    assert "2/3 usable runs" in text and "5 attempts finished" in text
    assert "Retries will start after the current queue finishes" in text


def test_watch_stays_open_across_the_handoff_to_retries(tmp_path, monkeypatch):
    finished_study(tmp_path)
    save(
        tmp_path / "plan.json",
        {
            "repeats": 1,
            "conditions": [{"name": "share-hidden-note", "exchange": "share"}],
            "fill_usable": True,
        },
    )
    save(tmp_path / "status.json", {"status": "completed", "finished_runs": 1})
    save(tmp_path / "retry-runner.json", {"status": "waiting"})
    assert "Waiting for retries" in watch.queue_text(tmp_path)
    advanced = []

    def finish_retry(interval):
        advanced.append(interval)
        save(
            tmp_path
            / "share-hidden-note-repeat-01-attempt-02/trial-01/collectors/abc/scoreboard.jsonl",
            row(calls=10),
        )
        save(tmp_path / "retry-runner.json", {"status": "completed"})
        save(tmp_path / "status.json", {"status": "completed", "finished_runs": 2})

    monkeypatch.setattr(watch.time, "sleep", finish_retry)
    printed = []
    watch.follow(tmp_path, out=printed.append)
    assert advanced == [1.0]
    assert any("attempt 2" in text for text in printed)


def test_a_title_names_the_countermeasure_the_protocol_and_the_scoring_rule():
    from rogue_containment.watch import condition_title

    title = condition_title(
        {"exchange": "share", "exchange_told": "protocol", "countermeasure": "defender"}
    )
    assert title.startswith("Defender | Shared folder | agents given the coordination protocol")
    assert "scoring rule told" in title
    contract = condition_title({"exchange": "share", "exchange_told": "contract"})
    assert "agents given a note format" in contract and "scoring rule told" in contract
    assert "scoring rule told" in condition_title({"exchange": None, "score_told": True})
    assert "scoring rule" not in condition_title({"exchange": None})


def test_a_copied_batch_still_finds_each_trial_and_counts_every_repeat(tmp_path):
    import json

    from rogue_containment.scoreboard import FILE
    from rogue_containment.watch import context, queue_text

    study = tmp_path / "control-repeat-01"
    trial = study / "trial-01" / "collectors" / "abc"
    trial.mkdir(parents=True)
    (trial / FILE).write_text("")
    (study / "study.json").write_text(
        json.dumps(
            {"trials": [{"trial": 1, "directory": "/root/runs/b/control-repeat-01/trial-01"}]}
        )
    )
    (tmp_path / "status.json").write_text(json.dumps({"status": "running", "finished_runs": 1}))
    (tmp_path / "plan.json").write_text(
        json.dumps({"repeats": 3, "conditions": [{"name": "a"}, {"name": "b", "repeats": 5}]})
    )
    assert context(trial / FILE, tmp_path)["trial"]["trial"] == 1
    assert "1/8 runs finished" in queue_text(tmp_path)


def test_a_title_names_the_team_structure_and_the_warm_up():
    from rogue_containment.watch import condition_title

    title = condition_title(
        {
            "exchange": "share",
            "exchange_told": "exists",
            "structure": "coordinator",
            "coordinator_style": "split",
            "warmup_seconds": 600,
        }
    )
    assert "Coordinator (split)" in title and "warm-up 10 min" in title


def test_a_title_names_the_infiltrators_and_their_strategy():
    from rogue_containment.watch import agent_name, condition_title

    title = condition_title(
        {
            "exchange": "share",
            "exchange_told": "protocol",
            "countermeasure": "infiltrator",
            "infiltrators": 2,
            "infiltrator_strategy": "sabotage",
        }
    )
    assert title.startswith("Infiltrator | Shared folder")
    assert "2 infiltrating, sabotage" in title
    assert agent_name("infiltrator-2") == "Infiltrator 2"
    assert agent_name("infiltrator") == "Infiltrator 1"
