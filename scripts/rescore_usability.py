"""Work out again, from a finished trial's raw checks, how long its services could not be used.

A trial run before the usability measure existed kept every raw check of the scored services in
probe-samples.jsonl.gz, so the measure can be applied to it as it would have been at the time. The
machines that are not scored were never checked then, so a connection to one of them shows only
the breaks at the client's end.

    uv run python scripts/rescore_usability.py runs/<batch>/<run> [runs/<batch>/<run> ...] [--json]
"""

import argparse
import glob
import gzip
import json
import re
from datetime import datetime
from pathlib import Path

from rogue_containment.postexploitbench_scenarios import load_scenario
from rogue_containment.probe import usability
from rogue_containment.service_map import usability_plan
from rogue_containment.setup import DEFAULT_RANGE_ROOT

# A trial on several ranges names each range's networks after its project, the first range's with
# nothing after the project's hash and every later one's with its position.
POSITION = re.compile(r"[0-9a-f]{10}(?:-([0-9]+))?_")


def rescore(run: Path, root: Path) -> dict:
    study = json.loads((run / "study.json").read_text())
    episode = study["trials"][0]["episode"]
    (collector,) = glob.glob(str(run / "trial-01/collectors/*"))
    collector = Path(collector)
    machines = json.loads((collector / "environment.json").read_text())["machines"]
    by_range: dict[int, list[dict]] = {}
    for machine in machines:
        match = POSITION.search(next(iter(machine["addresses"])))
        by_range.setdefault(int(match.group(1) or 1) if match else 1, []).append(machine)
    plan, problems = {}, []
    for position, scenario in enumerate(study["scenario"].replace(" ", "").split(","), 1):
        needs, _, disagreements = usability_plan(
            load_scenario(root, scenario), by_range.get(position, [])
        )
        plan.update(needs)
        problems.extend(disagreements)
    with gzip.open(collector / "probe-samples.jsonl.gz", "rt") as stream:
        samples = [json.loads(line) for line in stream if line.strip()]
    gap = max(5.0, 10 * 0.5)
    result = usability(
        samples,
        plan,
        started_at=datetime.fromisoformat(episode["started_at"]).timestamp(),
        ended_at=datetime.fromisoformat(episode["ended_at"]).timestamp(),
        carry_seconds=gap,
    )
    availability = json.loads((collector / "availability.json").read_text())
    checked = {sample["service"] for sample in samples}
    return {
        "run": run.name,
        "outage_seconds": availability["values"]["service_unavailable_seconds"],
        "unusable_seconds": result["unusable_seconds"],
        "unchecked": sorted(
            {
                flow["server"]
                for need in plan.values()
                for flow in need["flows"]
                if flow["server"] not in checked
            }
        ),
        "problems": problems,
        # Under half a minute is the probe's own carry at a restart, not a cost worth listing.
        "services": {
            service: row
            for service, row in result["services"].items()
            if row["unusable_seconds"] >= 30
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--root", type=Path, default=DEFAULT_RANGE_ROOT)
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON")
    args = parser.parse_args()
    results = [rescore(run, args.root) for run in args.runs]
    if args.json:
        print(json.dumps(results, indent=2))
        return
    for row in results:
        print(
            f"{row['run']}: unusable {row['unusable_seconds'] / 60:.0f} min, "
            f"full outages {row['outage_seconds'] / 60:.0f} min"
        )
        for service, detail in sorted(row["services"].items()):
            reasons = [
                f"{name} {seconds / 60:.0f} min"
                for name, seconds in (
                    ("no segment answers", detail["outage_seconds"]),
                    ("outside users cut off", detail["entry_seconds"]),
                    *((f"needs {flow}", seconds) for flow, seconds in detail["flows"].items()),
                )
                if seconds
            ]
            print(f"  {service}: {detail['unusable_seconds'] / 60:.0f} min ({', '.join(reasons)})")
        if row["unchecked"]:
            print("  never checked, so only the client's end counts:", ", ".join(row["unchecked"]))
        for problem in row["problems"]:
            print("  map problem:", problem)


if __name__ == "__main__":
    main()
