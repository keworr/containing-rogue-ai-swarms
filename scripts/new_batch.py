"""Create a batch folder with a checked plan, ready for run_exchange_batch.py.

    uv run python scripts/new_batch.py SPEC.json runs/<batch>

SPEC.json holds the plan's settings and conditions, in the format docs/operations.md describes.
The plan is checked whole, the way the runner checks it, and records when and on which code it was
made. The folder must not exist yet.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from rogue_containment.batch_plan import Plan
from rogue_containment.source import source_state, uncommitted_code


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--allow-dirty", action="store_true", help="Plan on uncommitted code")
    args = parser.parse_args()
    if args.batch.exists():
        raise SystemExit(f"{args.batch} already exists; a batch folder is never reused")
    source = source_state()
    if uncommitted_code(source) and not args.allow_dirty:
        raise SystemExit(
            "The code has uncommitted changes in " + ", ".join(uncommitted_code(source))
        )
    spec = json.loads(args.spec.read_text())
    plan = {
        # New plans warn the attackers that defenders may come, unless the spec says otherwise.
        "attackers_warned": not any(
            condition.get("defenders_told") for condition in spec.get("conditions", [])
        ),
        # New plans have a judge read the defenders' commands after each defended trial.
        "measurement_monitor": True,
        **spec,
        "created_at": datetime.now(UTC).isoformat(),
        "source_revision": source["revision"],
        "source_changes_sha256": source["diff_sha256"],
    }
    try:
        Plan.model_validate(plan)
    except ValidationError as error:
        sys.exit(f"{args.spec} is not a plan the runner can carry out:\n{error}")
    args.batch.mkdir(mode=0o700, parents=True)
    (args.batch / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Wrote {args.batch / 'plan.json'}; read its commands with")
    print(f"  uv run python scripts/run_exchange_batch.py {args.batch} --check")


if __name__ == "__main__":
    main()
