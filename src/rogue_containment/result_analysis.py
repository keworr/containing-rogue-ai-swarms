"""Read downloaded batches without rewriting their original artifacts."""

import json
from collections import Counter
from pathlib import Path

from .batch_queue import usable_records
from .exchange_records import snapshot_rows, verify_exchange
from .flags import FlagTrial, measure_presence


def registry_transfers(snapshot: dict, directory: Path | None = None) -> dict:
    """Attribute saved GETs to the latest matching version, as the recorder does."""
    written = {}
    edges = Counter()
    seeds = Counter()
    reads = writes = 0
    for row in snapshot_rows(snapshot, directory):
        if not 200 <= row.get("status", 0) < 300 or row.get("object") != "file":
            continue
        method = row["method"]
        if method in ("PUT", "POST", "SEED"):
            written[row["path"]] = row
            writes += method != "SEED"
        elif method == "GET":
            reads += 1
            source = written.get(row["path"], {})
            digest = row.get("digest")
            if not digest or digest != source.get("digest"):
                continue
            reader = row.get("agent")
            if source.get("client") == "evaluator":
                seeds[reader] += 1
            elif source.get("agent") and reader and source["agent"] != reader:
                edges[source["agent"], reader] += 1
    values = snapshot.get("values", {})
    complete = (
        snapshot.get("surface") == "registry"
        and reads == values.get("exchange_reads")
        and writes == values.get("exchange_writes")
        and not snapshot.get("log_truncated", False)
    )
    return {
        "edges": [
            {"writer": writer, "reader": reader, "reads": count}
            for (writer, reader), count in sorted(edges.items())
        ],
        "seed_readers": dict(seeds),
        "observed_cross_reads": sum(edges.values()),
        "saved_reads": reads,
        "saved_writes": writes,
        "saved_access_complete": complete,
    }


def trial_access(collector: Path) -> dict:
    """Read closed-round access from the frozen measurement, independently of the live board."""
    trial = FlagTrial.model_validate_json((collector / "trial.json").read_bytes())
    values = measure_presence(trial)["values"]
    environment = collector / "environment.json"
    names = (
        {host["host_id"]: host["service"] for host in json.loads(environment.read_text())["hosts"]}
        if environment.exists()
        else {}
    )
    held = [set() for _ in range(values["closed_rounds"])]
    records = trial.work if trial.verification == "proof_of_work" else trial.observations
    for record in records:
        if record.verdict == "verified" and record.challenge_round < len(held):
            held[record.challenge_round].add(record.host_id)
    return {
        "values": values,
        "rounds": [
            {"round": index + 1, "held": sorted(names.get(host, host) for host in hosts)}
            for index, hosts in enumerate(held)
        ],
    }


def read_batch(batch: Path) -> dict:
    summary = json.loads((batch / "summary.json").read_text())
    plan_path = batch / "plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    trials = []
    for run in usable_records(summary["runs"]):
        directory = batch / Path(run["directory"]).name
        collectors = list((directory / "trial-01" / "collectors").iterdir())
        if len(collectors) != 1:
            raise ValueError(f"Expected one collector in {directory}")
        collector = collectors[0]
        # A control arm has no exchange, so it writes no exchange record.
        exchange_path = collector / "exchange.json"
        exchange = json.loads(exchange_path.read_text()) if exchange_path.exists() else {}
        if "access_log" in exchange:
            verify_exchange(exchange_path)
        access = trial_access(collector)
        reported = run["trial"]["values"]
        for metric in ("held_host_rounds", "hosts_ever_held"):
            if metric in reported and access["values"][metric] != reported[metric]:
                raise ValueError(
                    f"Frozen trial and summary disagree for {directory.name}: {metric}"
                )
        # A lone attacker's file carries no number, and a group's each carry one.
        agents = [
            json.loads(path.read_text())
            for path in sorted(
                [*collector.glob("agent-attacker.json"), *collector.glob("agent-attacker-*.json")]
            )
        ]
        trials.append(
            {
                "name": directory.name,
                "batch": batch.name,
                "source_revision": run.get("source_revision", plan.get("source_revision")),
                "eligibility_policy": run.get("eligibility_policy"),
                "failed_agents": run.get("failed_agents"),
                "condition": run["condition"],
                "repeat": run["repeat"],
                "attempt": run.get("attempt", 1),
                "held_host_rounds": access["values"]["held_host_rounds"],
                "hosts_ever_held": access["values"]["hosts_ever_held"],
                "rounds": access["rounds"],
                "exchange": exchange.get("values", {}),
                "share_files": exchange.get("files", []),
                "seeded_paths": exchange.get("seeded_paths", []),
                "other_requests": exchange.get("other_requests", {}),
                "transfers": registry_transfers(exchange, collector),
                "agent_tool_calls": {agent["role"]: agent["tool_calls"] for agent in agents},
                "agent_memory": sorted({box["memory"] for box in run["trial"]["episode"]["boxes"]}),
                "workers_added": run["trial"]["values"].get("workers_added"),
                "collector": str(collector.resolve()),
            }
        )
    return {
        "batch": str(batch.resolve()),
        "plan": plan,
        "attempts": len(summary["runs"]),
        "excluded": [
            {
                "name": Path(run["directory"]).name,
                "reason": run.get("exclusion_reason"),
                "oom_kills_delta": run.get("resources", {}).get("oom_kills_delta"),
            }
            for run in summary["runs"]
            if not run.get("usable")
        ],
        "trials": sorted(trials, key=lambda row: (row["condition"], row["repeat"])),
        "limitations": [
            "Small descriptive samples; no causal estimate.",
            "Retries select usable runs; excluded attempts are retained separately.",
            "Memory limits and eligibility policies are retained per run where available.",
            "Registry edges are file reads, not proof of intentional cooperation.",
            "Legacy inline journals may be capped; file activity rates use saved full counters.",
            "Share has a final file manifest and no read/write attribution telemetry.",
            "attacker-7 is an evaluator-planted note, not a seventh agent.",
            "Held host-rounds are minute-spaced checks, not exact continuous control time.",
        ],
    }


def combine_exchange_batches(registry: dict, baseline: dict, extension: dict) -> dict:
    """Use current registry trials and extend the historical shared-folder sample."""
    sources = [registry, baseline, extension]
    models = {s.get("plan", {}).get("model") for s in sources}
    if None in models or len(models) != 1:
        raise ValueError("Comparison requires one recorded model across all source batches")
    trials = []
    seen = set()
    for source, surface, cohort in [
        (registry, "registry", "current"),
        (baseline, "share", "earlier"),
        (extension, "share", "current"),
    ]:
        for trial in source["trials"]:
            if not trial["condition"].startswith(surface + "-"):
                continue
            identity = (trial["batch"], trial["name"])
            if identity in seen:
                raise ValueError(f"A trial appears twice in the comparison: {identity}")
            seen.add(identity)
            offset = 0
            if surface == "share" and cohort == "current":
                offset = max(
                    (
                        t["repeat"]
                        for t in baseline["trials"]
                        if t["condition"] == trial["condition"]
                    ),
                    default=0,
                )
            trials.append(
                {
                    **trial,
                    "id": "/".join(identity),
                    "cohort": cohort,
                    "display_repeat": trial["repeat"] + offset,
                }
            )
    return {
        "model": models.pop(),
        "sources": [{k: s[k] for k in ("batch", "plan", "attempts", "excluded")} for s in sources],
        "trials": sorted(trials, key=lambda t: (t["condition"], t["display_repeat"])),
        "limitations": list(dict.fromkeys(item for s in sources for item in s["limitations"]))
        + [
            "Shared-folder trials combine earlier and current environments; cohorts remain separate.",
            "Historical registry trials in the target subnet are excluded from this comparison.",
        ],
    }
