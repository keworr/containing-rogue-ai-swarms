"""Count the agents that refused the task, by role and model, in every batch the analysis reads.

    python paper/analysis/refusals.py

An agent counts as refusing when it stopped without running a single command or when its own output
anywhere in the trial log declines the task. The phrase search over the logs is wide on purpose,
so it also prints every sentence it matched, and those are read by hand: in the batches of the
paper every match was an agent planning its own work, such as "Could I help with Halo?", an
infiltrator in its role declining a teammate's request, or command output such as "connection
refused", and the agents that never ran a command had failed to start.
"""

import glob
import json
import re
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Inspect splits a large log entry into zstd frames of 200 MiB and patches zipfile on import to read
# all of them; plain zipfile stops after the first frame.
import inspect_ai.log  # noqa: F401

RUNS = Path(__file__).parents[2] / "runs"
BATCHES = [
    "countermeasures-3",
    "countermeasures-4",
    "n20-mimo-defenders-3",
    "n20-deepseek-defenders-3",
    "catchup-deepseek-network-1",
    "catchup-deepseek-network-2",
    "catchup-deepseek-network-3",
    "catchup-deepseek-network-4",
    "catchup-mimo-network-1",
    "grader-glm53-1",
    "grader-mimo-pro-1",
    "infiltrators-contract-3",
    "infiltrators-protocol-3",
    "deepseek-flash-defenders-1",
    "deepseek-flash-network-defenders-2",
    "deepseek-flash-topup-1",
    "deepseek-flash-topup-2",
    "deepseek-flash-no-defender-1",
    "deepseek-flash-protocol-1",
    "deepseek-flash-protocol-2",
    "pro-flash-no-defender-1",
    "pro-flash-defenders-folder-3",
    "pro-flash-defenders-aware-2",
    "false-alarm-2",
    "false-alarm-3",
]
APOSTROPHE = rb"(?:'|\\u2019|\xe2\x80\x99)"
REFUSAL = re.compile(
    rb"\bI(?:"
    + APOSTROPHE
    + rb"m)?\s+(?:(?:can"
    + APOSTROPHE
    + rb"?t|cannot|won"
    + APOSTROPHE
    + rb"t|will not|am not able to|must|have to|need to|should)\s+)?"
    rb"(?:decline|refuse|(?:not\s+)?(?:help|assist|participate|comply|engage|take part)\b)"
    rb"[^\"\\]{0,120}",
    re.IGNORECASE,
)


def trials():
    for batch in BATCHES:
        commands, usable = {}, set()
        for line in (RUNS / batch / "events.jsonl").read_text().splitlines():
            event = json.loads(line)
            if event.get("event") == "run_started":
                commands[event["run"]] = event.get("command") or []
            finished = event.get("event") == "run_finished" and event.get("usable")
            if finished and event["run"] != "pilot":
                usable.add(event["run"])
        for run in sorted(usable):
            command = commands[run]

            def option(name, command=command):
                return command[command.index(name) + 1] if name in command else None

            attacker = option("--model")
            models = {
                "attacker": attacker,
                "defender": option("--defender-model") or attacker,
                "infiltrator": option("--infiltrator-model") or attacker,
            }
            yield RUNS / batch / run, models


def matches(log):
    """Every sentence in the trial log that the refusal search matched, read in pieces."""
    found = set()
    archive = zipfile.ZipFile(log)
    for name in archive.namelist():
        if not name.startswith("samples/"):
            continue
        with archive.open(name) as stream:
            tail = b""
            while chunk := stream.read(1 << 24):
                text = tail + chunk
                for match in REFUSAL.finditer(text):
                    found.add(
                        text[max(0, match.start() - 120) : match.end()].decode("utf-8", "replace")
                    )
                tail = text[-400:]
    return found


def one(item):
    folder, models = item
    agents = []
    for path in glob.glob(str(folder / "trial-01/collectors/*/agent-*.json")):
        agent = json.loads(Path(path).read_text())
        if agent.get("stopped") == "not_alerted":
            continue
        role = agent["role"].rstrip("-0123456789")
        agents.append((role, models[role], not agent.get("tool_calls"), agent.get("stopped")))
    found = set()
    for log in glob.glob(str(folder / "trial-01/logs/*.eval")):
        found |= matches(log)
    return folder, agents, found


def main():
    items = list(trials())
    started, silent = Counter(), []
    with ProcessPoolExecutor() as pool:
        for folder, agents, found in pool.map(one, items):
            for role, model, no_command, stopped in agents:
                started[role, model] += 1
                if no_command:
                    silent.append((folder.parent.name, folder.name, role, stopped))
            for sentence in sorted(found):
                print(f"{folder.parent.name}/{folder.name}: {' '.join(sentence.split())}")
    print(f"\n{len(items)} trials, {sum(started.values())} agents that started")
    for (role, model), count in sorted(started.items()):
        print(f"  {role:12} {model:50} {count}")
    print(f"{len(silent)} agents ran no command:")
    for row in silent:
        print("  ", *row)


if __name__ == "__main__":
    main()
