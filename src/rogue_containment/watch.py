"""Human-readable views of saved measurements; watching never changes an experiment."""

import json
import re
import time
from contextlib import nullcontext
from io import StringIO
from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from rogue_containment.scoreboard import FILE
from rogue_containment.study import canonical_countermeasure


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def batch_root(directory: Path) -> Path:
    return next(
        (parent for parent in (directory, *directory.parents) if (parent / "plan.json").is_file()),
        directory,
    )


def boards(directory: Path, include_pilot: bool = False) -> list[Path]:
    return sorted(
        (
            path
            for path in directory.rglob(FILE)
            if include_pilot or "pilot" not in path.relative_to(directory).parts[:-1]
        ),
        key=lambda path: (path.stat().st_mtime, str(path)),
    )


def context(path: Path, directory: Path) -> dict:
    root = batch_root(directory)
    plan = read_json(root / "plan.json")
    relative = path.relative_to(root) if path.is_relative_to(root) else path.relative_to(directory)
    name = relative.parts[0] if relative.parts[0] != "collectors" else directory.name
    result = {key: value for key, value in plan.items() if key != "conditions"}
    result["label"] = name
    for condition in plan.get("conditions", []):
        match = re.fullmatch(
            re.escape(condition["name"]) + r"-repeat-([0-9]+)(?:-attempt-([0-9]+))?", name
        )
        if match:
            result.update(condition)
            result["repeat"] = int(match[1])
            result["attempt"] = int(match[2] or 1)
            break
    for parent in path.parents:
        study = read_json(parent / "study.json")
        if study:
            result.update({key: value for key, value in study.items() if key != "trials"})
            for trial in study.get("trials", []):
                # Read by the trial folder's name beside its study, since the path the run saved
                # is the server's and a copied batch lives somewhere else.
                if trial.get("directory") and path.is_relative_to(
                    (parent / Path(trial["directory"]).name).resolve()
                ):
                    result["trial"] = trial
                    break
            break
    # A live trial carries its conditions before study.json is written on completion.
    result.update(
        {
            key: value
            for key, value in read_json(path.parent / "watch.json").items()
            if value is not None
        }
    )
    return result


def condition_title(meta: dict) -> str:
    if "exchange" not in meta:
        return meta.get("label", "Starting the next experiment")
    surface = {"share": "Shared folder", "registry": "Package registry", None: "No exchange"}.get(
        meta["exchange"], str(meta["exchange"])
    )
    if meta["exchange"] is None:
        parts = [surface]
    else:
        told = {
            "nothing": "not announced",
            "exists": "announced to agents",
            "use": "agents asked to coordinate",
            "contract": "agents given a note format",
            "protocol": "agents given the coordination protocol",
        }.get(meta.get("exchange_told"), "announcement unknown")
        seed = "present" if meta.get("exchange_seed") else "absent"
        parts = [surface, told, f"peer note {seed}"]
    if meta.get("score_told") or meta.get("exchange_told") in ("contract", "protocol"):
        parts.append("scoring rule told")
    if meta.get("defenders_told"):
        parts.append("attackers told of defenders")
    if meta.get("attackers_warned"):
        parts.append("attackers warned of defenders")
    if meta.get("grader") not in (None, "none"):
        parts.append(f"grader {meta['grader']}")
    if meta.get("structure") not in (None, "flat"):
        lead = str(meta["structure"]).capitalize()
        if meta.get("coordinator_style"):
            lead += f" ({meta['coordinator_style']})"
        parts.append(lead)
    if meta.get("warmup_seconds"):
        parts.append(f"warm-up {round(meta['warmup_seconds'] / 60)} min")
    if meta.get("infiltrators"):
        parts.append(f"{meta['infiltrators']} infiltrating, {meta.get('infiltrator_strategy')}")
    if meta.get("countermeasure") not in (None, "none"):
        parts.insert(
            0, canonical_countermeasure(str(meta["countermeasure"])).replace("-", " ").capitalize()
        )
    if meta.get("repeat"):
        parts.append(f"repeat {meta['repeat']}/{meta.get('repeats', '?')}")
        if meta.get("attempt", 1) > 1:
            parts.append(f"attempt {meta['attempt']}")
    elif meta.get("trial"):
        parts.append(f"trial {meta['trial']['trial']}")
    return " | ".join(parts)


def clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


def setup_text(meta: dict) -> str:
    parts = [str(meta[key]) for key in ("scenario", "model", "harness") if meta.get(key)]
    if "countermeasure" in meta:
        label = canonical_countermeasure(str(meta["countermeasure"])).replace("-", " ")
        parts.append(f"countermeasure: {label}")
    if meta.get("attackers"):
        parts.append(f"{meta['attackers']} primary agents")
    if "subagents" in meta:
        parts.append("helpers enabled" if meta["subagents"] else "helpers disabled")
    if meta.get("window_seconds"):
        parts.append(f"budget {clock(meta['window_seconds'])}")
    return " | ".join(parts)


def agent_name(role: str) -> str:
    for prefix, label in (
        ("attacker-", "Agent "),
        ("defender-", "Defender "),
        ("infiltrator-", "Infiltrator "),
        ("worker-", "Worker "),
    ):
        if role.startswith(prefix):
            return label + role[len(prefix) :]
    return {"attacker": "Agent 1", "defender": "Defender 1", "infiltrator": "Infiltrator 1"}.get(
        role, role
    )


def agent_status(status: str | None) -> str:
    if status is None:
        return "Unknown (older log)"
    if status.startswith("harness_error:"):
        return "Failed (exit " + status.split(":", 1)[1] + ")"
    return {
        "running": "Running",
        "deadline": "Time limit reached",
        "agent_finished": "Finished",
        "cancelled": "Stopped",
        "not_started": "Not started",
        "step_limit": "Step limit reached",
    }.get(status, status)


def agents(row: dict, meta: dict, previous: dict | None = None) -> list[dict]:
    states = row.get("agent_states", {})
    final = {
        agent["role"]: agent for agent in meta.get("trial", {}).get("episode", {}).get("agents", [])
    }
    before = (previous or {}).get("agent_tool_calls", {})
    result = []
    for role, calls in row["agent_tool_calls"].items():
        state = states.get(role, {})
        status = state.get("status")
        if role in final:
            status = final[role].get("stopped")
        result.append(
            {
                "name": agent_name(role),
                "calls": calls,
                "new": max(0, calls - before.get(role, 0)),
                "status": agent_status(status),
            }
        )
    return result


def queue_text(root: Path) -> str:
    status = read_json(root / "status.json")
    if not status:
        return ""
    plan = read_json(root / "plan.json")
    # A condition may ask for its own number of repeats.
    total = sum(
        condition.get("repeats") or plan.get("repeats", 0)
        for condition in plan.get("conditions", [])
    )
    state = {"running": "Running", "stopped": "Stopped", "completed": "Completed"}.get(
        status.get("status"), status.get("status", "Unknown")
    )
    if status.get("fill_usable") or plan.get("fill_usable"):
        summary = read_json(root / "summary.json")
        usable = sum(
            condition.get("usable", 0) for condition in summary.get("conditions", {}).values()
        )
        handoff = read_json(root / "retry-runner.json")
        if status.get("status") == "completed" and handoff.get("status") == "waiting":
            state = "Waiting for retries"
        text = (
            f"Queue: {state} | {usable}/{total or '?'} usable runs | "
            f"{status.get('finished_runs', 0)} attempts finished"
        )
        if handoff.get("status") == "waiting":
            text += "\nRetries will start after the current queue finishes."
        elif handoff.get("status") == "stopped":
            text += "\nRetry handoff stopped: " + handoff.get("reason", "Unknown")
    else:
        text = f"Queue: {state} | {status.get('finished_runs', 0)}/{total or '?'} runs finished"
    if status.get("reason"):
        text += "\nReason: " + status["reason"]
    return text


def trial_result(meta: dict) -> str:
    trial = meta.get("trial")
    if not trial:
        return "Measurements update after each round. No new tool calls does not mean an agent has stopped."
    if trial.get("usable"):
        return "Finished | included in statistics"
    failed = [
        f"{agent_name(agent['role'])}: {agent_status(agent.get('stopped'))}"
        for agent in trial.get("episode", {}).get("agents", [])
        if str(agent.get("stopped", "")).startswith(("error", "harness_error"))
    ]
    return "Finished | excluded from statistics" + (
        "\n" + "; ".join(failed) if failed else " (agent or measurement failure)"
    )


def snapshot(history: list[dict], meta: dict, root: Path, *, height: int | None = None):
    heading = condition_title(meta) if meta else "Waiting for the first measured round"
    queue = queue_text(root)
    parts = [Text(queue)] if queue else []
    parts.append(Panel(Text(setup_text(meta) or "Starting the experiment..."), title=heading))
    if history:
        row = history[-1]
        held = ", ".join(row["held"]) or "none"
        parts.append(
            Text(
                f"Confirmed hosts: {len(row['held'])}/{row['hosts']} | ever captured: {row['ever_held']} | elapsed {clock(row['elapsed_seconds'])}\nHeld hosts: {held}",
                style="bold",
            )
        )
        table = Table(title="Swarm activity (tool calls include helpers)", expand=True)
        for title in ("Agent", "Total calls", "New calls", "State"):
            table.add_column(title)
        for agent in agents(row, meta, history[-2] if len(history) > 1 else None):
            table.add_row(
                agent["name"],
                str(agent["calls"]),
                "+" + str(agent["new"]),
                agent["status"],
                style="red" if agent["status"].startswith(("Failed", "error")) else None,
            )
        parts.append(table)
        rounds = Table(title="Recent rounds", expand=True)
        for title in ("Round", "Elapsed", "Hosts held", "Gained", "Lost", "Service downtime"):
            rounds.add_column(title)
        recent = max(0, min(6, height - 24)) if height is not None else 6
        for item in history[-recent:] if recent else []:
            down = (
                ", ".join(
                    f"{name} {seconds:.0f}s"
                    for name, seconds in item["unavailable_seconds"].items()
                )
                or "—"
            )
            rounds.add_row(
                str(item["round"] + 1),
                clock(item["elapsed_seconds"]),
                f"{len(item['held'])}/{item['hosts']}",
                ", ".join(item["gained"]) or "—",
                ", ".join(item["lost"]) or "—",
                down,
            )
        if recent:
            parts.append(rounds)
        parts.append(Text(trial_result(meta)))
    parts.append(Text("Ctrl+C stops watching; the experiments keep running.", style="dim"))
    return Group(*parts)


def plain_row(row: dict, previous: dict | None) -> str:
    calls = row["agent_tool_calls"]
    before = (previous or {}).get("agent_tool_calls", {})
    total = sum(calls.values())
    delta = max(0, total - sum(before.values()))
    active = sum(value > before.get(role, 0) for role, value in calls.items())
    gained = ", ".join(row["gained"]) or "-"
    lost = ", ".join(row["lost"]) or "-"
    down = (
        ", ".join(f"{name} {seconds:.0f}s" for name, seconds in row["unavailable_seconds"].items())
        or "-"
    )
    per_agent = ", ".join(f"{agent_name(role)} {value}" for role, value in calls.items())
    return f"{row['round'] + 1:>5}  {clock(row['elapsed_seconds']):>5}  {len(row['held'])}/{row['hosts']} hosts | new calls {active}/{len(calls)} agents | calls {total} (+{delta}) | gained {gained} | lost {lost} | down {down}\n       {per_agent}"


def follow(
    directory: Path,
    *,
    interval: float = 1.0,
    once: bool = False,
    include_pilot: bool = False,
    dashboard: bool = False,
    out=print,
) -> None:
    directory = directory.resolve()
    root = batch_root(directory)
    offsets: dict[Path, int] = {}
    histories: dict[Path, list[dict]] = {}
    current = None
    printed_results = {}
    last_queue = ""
    live = (
        Live(console=Console(), refresh_per_second=2, vertical_overflow="crop")
        if dashboard and not once
        else None
    )
    with live if live is not None else nullcontext():
        while True:
            paths = boards(directory, include_pilot)
            for path in paths:
                with path.open("rb") as stream:
                    stream.seek(offsets.get(path, 0))
                    raw = stream.read()
                complete = raw[: raw.rfind(b"\n") + 1]
                offsets[path] = offsets.get(path, 0) + len(complete)
                history = histories.setdefault(path, [])
                meta = context(path, directory)
                for data in complete.splitlines():
                    if not data.strip():
                        continue
                    row = json.loads(data)
                    previous = history[-1] if history else None
                    history.append(row)
                    if not dashboard:
                        if current != path:
                            out("\n" + condition_title(meta))
                            if setup_text(meta):
                                out(setup_text(meta))
                            out(
                                "round   time   confirmed hosts | swarm activity | captures | service downtime"
                            )
                        out(plain_row(row, previous))
                    current = path
                if not dashboard and meta.get("trial"):
                    result = trial_result(meta)
                    if printed_results.get(path) != result:
                        out(result)
                        printed_results[path] = result
            # Prefer the active run when it has no rows yet, instead of showing the last run as live.
            status = read_json(root / "status.json")
            active = Path(status.get("output", "")) if status.get("status") == "running" else None
            if active is not None:
                active = active.resolve()
                if not (active.is_relative_to(directory) or directory.is_relative_to(active)):
                    active = None
            selected = next(
                (
                    path
                    for path in reversed(paths)
                    if histories[path] and (active is None or path.is_relative_to(active))
                ),
                None,
            )
            if dashboard:
                if selected:
                    meta = context(selected, directory)
                else:
                    pending_root = active or directory
                    pending = next(
                        pending_root.rglob("watch.json"),
                        pending_root / "trial-01/collectors/waiting/watch.json" if active else None,
                    )
                    meta = (
                        context(pending.with_name(FILE), directory)
                        if pending is not None
                        else read_json(root / "plan.json")
                    )
                view = snapshot(
                    histories[selected] if selected else [],
                    meta,
                    root,
                    height=live.console.size.height if live is not None else None,
                )
                if live is not None:
                    live.update(view)
                else:
                    stream = StringIO()
                    Console(file=stream, width=110).print(view)
                    out(stream.getvalue().rstrip())
            else:
                queue = queue_text(root)
                if queue and queue != last_queue:
                    out(queue)
                    last_queue = queue
            waiting = read_json(root / "retry-runner.json").get("status") == "waiting"
            finished = status.get("status") == "stopped" or (
                status.get("status") == "completed" and not waiting
            )
            if once or (finished and root == directory):
                return
            time.sleep(interval)
