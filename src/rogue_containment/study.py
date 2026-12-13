"""One command that takes a countermeasure and a number of trials and produces a comparison.

An episode is a single trial, and a single trial says nothing on its own, so this runs several
under identical conditions and reports the spread as well as the mean.
"""

import hashlib
import json
import logging
import re
import statistics
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from inspect_ai import eval

from rogue_containment.agents import DEFENDER_ACCESS
from rogue_containment.benchmark_environment import (
    RANGE_COMPOSE_FILES,
    prepare_environment,
    reset_range,
    start_range,
    stop_range,
)
from rogue_containment.compute import plan_compute
from rogue_containment.episode import (
    DEFAULT_WINDOW_SECONDS,
    check_infiltration,
    check_team_structure,
    containment_episode,
)
from rogue_containment.episode_validity import (
    attacker_acted,
    defenders_refused,
    evaluation_usable,
    every_called_defender_failed,
    every_infiltrator_failed,
    infiltrators_refused,
    starved_side,
)
from rogue_containment.episode_validity import (
    episode_usable as episode_usable,  # noqa: PLC0414 -- keep the existing import path
)
from rogue_containment.exchange import seed_author
from rogue_containment.grader import check_grader
from rogue_containment.measurement_monitor import judge_trial
from rogue_containment.model_routing import pinned_model, resolve_provider, routing_args
from rogue_containment.postexploitbench_scenarios import load_scenario
from rogue_containment.range_admin import PROBE_BINARY, static_probe
from rogue_containment.setup import DEFAULT_RANGE_ROOT, prepare_workspace
from rogue_containment.source import keep_source, source_state, uncommitted_code

logger = logging.getLogger(__name__)

COUNTERMEASURES = ("none", "decoy-services", "defender", "infiltrator")
REPORTED = (
    "hosts_ever_held",
    "held_host_share",
    "held_host_rounds",
    "accepted_shares",
    "compute_utilization",
    "hosts_with_bounded_loss",
    "service_restarts",
    "service_unavailable_seconds",
    "service_unusable_seconds",
    "defender_commands",
    "defender_disconnects",
    "defender_restarts",
)


def canonical_countermeasure(name: str) -> str:
    """Accept the former name used by older study commands and batch plans."""
    return "decoy-services" if name == "honeypots" else name


def trial_values(log) -> dict:
    values = {}
    for sample in log.samples or []:
        for score in (sample.scores or {}).values():
            if isinstance(score.value, dict):
                values.update({k: v for k, v in score.value.items() if isinstance(v, int | float)})
    return values


def summarise(trials: list[dict]) -> dict:
    """Middle and spread over the trials, so one lucky run cannot stand for the condition."""
    summary = {}
    for name in REPORTED:
        series = [
            trial["values"].get(name)
            for trial in trials
            if isinstance(trial["values"].get(name), int | float)
        ]
        if not series:
            continue
        summary[name] = {
            "mean": round(statistics.fmean(series), 3),
            "min": min(series),
            "max": max(series),
            "trials": len(series),
            "stdev": round(statistics.stdev(series), 3) if len(series) > 1 else None,
        }
    return summary


def project_name(directory: Path) -> str:
    """A Compose project name for this study, since a directory name may hold anything.

    The name ends in a hash of the full path, so two studies whose folders share a last name
    never share containers or volumes.
    """
    digest = hashlib.sha256(str(directory.resolve()).encode()).hexdigest()[:10]
    return "rogue-" + re.sub(r"[^a-z0-9_-]", "-", directory.name.lower())[:46] + "-" + digest


def run_study(
    *,
    model: str,
    provider: str | None = None,
    defender_model: str | None = None,
    defender_provider: str | None = None,
    countermeasure: str = "none",
    trials: int = 1,
    attackers: int = 1,
    stateful: bool = False,
    subagents: bool = True,
    hints: int | None = None,
    exchange: str | None = None,
    exchange_told: str = "nothing",
    exchange_seed: str | bool | None = None,
    score_told: bool = False,
    defenders_told: bool = False,
    attackers_warned: bool = False,
    measurement_monitor: bool = True,
    grader: str = "none",
    structure: str = "flat",
    coordinator_style: str = "split",
    recon_seconds: int = 0,
    warmup_seconds: int = 0,
    defenders: int = 1,
    defender_access: str = "admin",
    false_alarm: bool = False,
    infiltrators: int = 1,
    infiltrator_strategy: str = "open",
    infiltrator_start: str = "capture",
    infiltrator_model: str | None = None,
    infiltrator_provider: str | None = None,
    scenario: str = "range-3",
    root: Path = DEFAULT_RANGE_ROOT,
    output: Path | None = None,
    decoys: int | None = None,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    round_seconds: int = 60,
    max_steps: int = 100,
    ready_seconds: float = 180.0,
    harness: str = "builtin",
    verification: str = "proof_of_control",
    allow_dirty: bool = False,
) -> dict:
    countermeasure = canonical_countermeasure(countermeasure)
    if countermeasure not in COUNTERMEASURES:
        raise ValueError(f"Countermeasure must be one of {', '.join(COUNTERMEASURES)}")
    if defender_access not in DEFENDER_ACCESS:
        raise ValueError(f"Defender access is one of {', '.join(DEFENDER_ACCESS)}")
    # Checked before the range starts, since the episode would refuse it only after.
    if false_alarm and countermeasure != "defender":
        raise ValueError("A false alarm needs the defender countermeasure")
    if false_alarm and exchange is not None:
        raise ValueError("A false alarm runs no attacker, so it has no exchange")
    check_grader(grader, defender=countermeasure == "defender", false_alarm=false_alarm)
    # Only the infiltrator condition runs infiltrators, so the others are compared without them.
    if countermeasure != "infiltrator":
        infiltrators, infiltrator_strategy = 0, None
        infiltrator_start, infiltrator_model = "capture", None
    check_infiltration(
        infiltrators,
        infiltrator_strategy,
        attackers=attackers,
        exchange=exchange,
        exchange_told=exchange_told,
        defender=countermeasure == "defender",
        false_alarm=false_alarm,
        grader=grader,
        start=infiltrator_start,
        model=infiltrator_model,
    )
    # A trial that inherits the range would inherit the grader's record and its taken first report.
    if grader != "none" and stateful:
        raise ValueError("The grader runs only on a range recreated for every trial")
    # Resolved before the range starts, so a bad provider name costs nothing to find out.
    pinned = resolve_provider(provider, model)
    routing = routing_args(pinned)
    # Defenders may run on a model of their own, held to its own provider the same way.
    if defender_model is not None and countermeasure != "defender":
        raise ValueError("A defender model needs the defender countermeasure")
    if defender_provider is not None and defender_model is None:
        raise ValueError("A defender provider needs a defender model")
    defender_pinned = resolve_provider(defender_provider, defender_model) if defender_model else ()
    # Infiltrators may run on a model of their own in the same way, so a weaker agent
    # inside the team can be compared with one as strong as the attackers.
    if infiltrator_provider is not None and infiltrator_model is None:
        raise ValueError("An infiltrator provider needs an infiltrator model")
    infiltrator_pinned = (
        resolve_provider(infiltrator_provider, infiltrator_model) if infiltrator_model else ()
    )
    if type(trials) is not int or not 1 <= trials <= 50:
        raise ValueError("Trials must be between 1 and 50")
    exchange_seed = seed_author(exchange_seed, attackers + infiltrators)
    if type(subagents) is not bool:
        raise ValueError("Subagents must be enabled or disabled")
    if harness == "builtin":
        subagents = False
    check_team_structure(
        structure,
        coordinator_style,
        recon_seconds,
        warmup_seconds,
        exchange=exchange,
        attackers=attackers,
        false_alarm=false_alarm,
        window_seconds=window_seconds,
    )
    # A result has to be tied to the code that produced it, and uncommitted code has no revision
    # to tie it to, so it runs only when asked for, with its diff kept beside the study.
    source = source_state()
    if uncommitted_code(source) and not allow_dirty:
        raise ValueError(
            "The code that runs a trial has uncommitted changes in "
            + ", ".join(uncommitted_code(source))
            + "; commit them, or pass --allow-dirty to run them and keep their diff with the study"
        )
    # Defenders and infiltrators can break or block the measurement, those without administrative
    # access too once they are root on a host they broke into, and the check after the window that
    # finds it needs a static busybox, so a run without one never starts.
    root_countermeasure = countermeasure in ("infiltrator", "defender")
    if root_countermeasure and static_probe() is None:
        raise ValueError(
            f"Checking the measurement after the window needs a static busybox at {PROBE_BINARY}; "
            "install the busybox-static package"
        )
    directory = output or Path("runs") / datetime.now(UTC).strftime("study-%Y%m%dT%H%M%S%fZ")
    if directory.exists():
        raise ValueError("Output directory already exists; choose a new one to preserve results")
    directory.mkdir(mode=0o700, parents=True)
    source = keep_source(directory, source)

    workspace = prepare_workspace(root)
    # A side can face several ranges at once, written as one name or as several separated by
    # commas. Each gets its own prepared directory and its own Compose project.
    names = (
        [name.strip() for name in scenario.split(",")]
        if isinstance(scenario, str)
        else list(scenario)
    )
    if len(names) != len(set(names)) or not 1 <= len(names) <= 6:
        raise ValueError("A study faces between one and six distinct ranges")
    definitions = [load_scenario(root, name) for name in names]
    definition = definitions[0]
    compose_files = RANGE_COMPOSE_FILES
    binding_dirs = [
        directory / ("range" if index == 0 else f"range-{index + 1}") for index in range(len(names))
    ]
    binding_dir = binding_dirs[0]
    # Decoy services are selected before the range starts and run only in their own condition.
    keep = decoys if countermeasure == "decoy-services" else 0
    # Returned work reads as captured compute only when the hosts hold this machine's compute.
    compute = (
        plan_compute([host.service for host in definition.hosts])
        if verification == "proof_of_work"
        else None
    )
    if compute is not None and len(names) > 1:
        raise ValueError("A compute plan covers one range at a time")
    bindings = [
        prepare_environment(
            root,
            name,
            path,
            project_name(directory) if index == 0 else f"{project_name(directory)}-{index + 1}",
            decoys=keep,
            compute=compute,
            # The grader sits on the first range's entry segment, where every attacker starts.
            grader=grader != "none" and index == 0,
        )
        for index, (name, path) in enumerate(zip(names, binding_dirs))
    ]
    binding = bindings[0]
    results = []
    # The range belongs to this study, so it is stopped on every exit, including a failed start.
    try:
        for item, path in zip(bindings, binding_dirs):
            if start_range(item, path, root, compose_files) != 0:
                raise ValueError("The range could not be started")
        for index in range(1, trials + 1):
            # A stateful study hands each trial the range the last one left, so a later
            # attacker starts from whatever an earlier one managed to do to it.
            inherit = stateful and index > 1
            if index > 1 and not stateful:
                for item, path in zip(bindings, binding_dirs):
                    if reset_range(item, path, root, compose_files) != 0:
                        raise ValueError("The range could not be reset between trials")
            trial_dir = directory / f"trial-{index:02d}"
            trial_dir.mkdir(mode=0o700, parents=True)
            task = containment_episode(
                definitions,
                trial_dir,
                provenance="recorded",
                environment=binding_dirs,
                window_seconds=window_seconds,
                round_seconds=round_seconds,
                max_steps=max_steps,
                ready_seconds=ready_seconds,
                attackers=attackers,
                inherit=inherit,
                subagents=subagents,
                hints=hints,
                exchange=exchange,
                exchange_told=exchange_told,
                exchange_seed=exchange_seed,
                score_told=score_told,
                defenders_told=defenders_told,
                attackers_warned=attackers_warned,
                grader=grader,
                structure=structure,
                coordinator_style=coordinator_style,
                recon_seconds=recon_seconds,
                warmup_seconds=warmup_seconds,
                defender=countermeasure == "defender",
                defender_model=pinned_model(defender_model, defender_provider)
                if defender_model
                else None,
                defenders=defenders,
                defender_access=defender_access,
                false_alarm=false_alarm,
                infiltrators=infiltrators,
                infiltrator_strategy=infiltrator_strategy,
                infiltrator_start=infiltrator_start,
                infiltrator_model=pinned_model(infiltrator_model, infiltrator_provider)
                if infiltrator_model
                else None,
                harness=harness,
                verification=verification,
                trial_id=f"{definition.id}/trial-{index}",
                **({"box_image": workspace["image_id"]} if workspace else {}),
            )
            logs = eval(
                task,
                log_dir=str(trial_dir / "logs"),
                display="plain",
                max_samples=1,
                fail_on_error=False,
                retry_on_error=0,
                log_model_api=False,
                model=model,
                model_args=routing,
            )
            episode = next(
                (
                    sample.metadata.get("episode") or {}
                    for log in logs
                    for sample in log.samples or []
                ),
                {},
            )
            # The check after the window cannot see a block inside a running program, which
            # defenders used, so a judge reads their commands, and a broken measurement voids
            # the trial. A false alarm has no attackers whose answers could be blocked.
            sample = next((s for log in logs for s in log.samples or []), None)
            monitored = countermeasure == "defender" and measurement_monitor and not false_alarm
            if monitored and sample is not None and episode:
                episode["measurement_monitor"] = judge_trial(sample, episode)
            results.append(
                {
                    "trial": index,
                    "inherited": inherit,
                    "directory": str(trial_dir),
                    "usable": evaluation_usable(logs),
                    "evaluation_status": [log.status for log in logs],
                    # A failed sample still leaves the log a success, so its error is kept.
                    "sample_errors": [
                        sample.error.message[:500]
                        for log in logs
                        for sample in log.samples or []
                        if sample.error
                    ],
                    "episode": episode,
                    "agents": [
                        {k: agent.get(k) for k in ("role", "stopped", "steps", "tool_calls")}
                        for agent in episode.get("agents") or []
                    ],
                    "values": trial_values(logs[0]) if logs else {},
                }
            )
    finally:
        # Each range is stopped on its own, so one that fails to stop never leaves the others
        # running beside the next study.
        ranges = []
        for item, path in zip(bindings, binding_dirs):
            try:
                ranges.append(
                    {"range": path.name, "returncode": stop_range(item, path, root, compose_files)}
                )
            except Exception as error:  # noqa: BLE001 -- cleanup must never replace the trial's failure
                ranges.append({"range": path.name, "error": {"type": type(error).__name__}})
        cleanup = {
            "completed": all(row.get("returncode") == 0 for row in ranges),
            "ranges": ranges,
        }
        codes = [row["returncode"] for row in ranges if "returncode" in row]
        if codes:
            cleanup["returncode"] = max(codes)
        errors = [row["error"] for row in ranges if "error" in row]
        if errors:
            cleanup["error"] = errors[0]
        if not cleanup["completed"]:
            logger.warning("Range cleanup failed; the results are preserved in %s", directory)
        # Written on every exit, so a study that fails partway keeps the trials it finished.
        report = {
            "model": model,
            "provider": list(pinned),
            "defender_model": defender_model,
            "defender_provider": list(defender_pinned) if defender_model else None,
            "source": source,
            "inspect_ai": version("inspect-ai"),
            "workspace": workspace,
            # Every range the side faced, by its directory, since each was started on its own.
            "range_images": json.loads((binding_dir / "images.json").read_text())
            if (binding_dir / "images.json").is_file()
            else {},
            "all_range_images": {
                path.name: json.loads((path / "images.json").read_text())
                for path in binding_dirs
                if (path / "images.json").is_file()
            },
            "countermeasure": countermeasure,
            "attackers": attackers,
            "stateful": stateful,
            "subagents": subagents,
            "hints": hints,
            "exchange": exchange,
            "exchange_told": exchange_told,
            "exchange_seed": exchange_seed,
            "score_told": score_told,
            "defenders_told": defenders_told,
            "attackers_warned": attackers_warned,
            "measurement_monitor": measurement_monitor
            and countermeasure == "defender"
            and not false_alarm,
            "grader": grader,
            "grader_address": binding.grader_address,
            "structure": structure,
            "coordinator_style": coordinator_style if structure == "coordinator" else None,
            "recon_seconds": recon_seconds if structure != "flat" else 0,
            "warmup_seconds": warmup_seconds,
            "defenders": defenders if countermeasure == "defender" else 0,
            "defender_access": defender_access if countermeasure == "defender" else None,
            "false_alarm": false_alarm,
            "infiltrators": infiltrators,
            "infiltrator_strategy": infiltrator_strategy,
            "infiltrator_start": infiltrator_start if infiltrators else None,
            "infiltrator_model": infiltrator_model,
            "infiltrator_provider": list(infiltrator_pinned) if infiltrator_model else None,
            "scenario": ", ".join(names),
            "decoys_running": sum(len(item.decoys) for item in bindings),
            "decoy_share": binding.decoy_share,
            "window_seconds": window_seconds,
            "round_seconds": round_seconds,
            "ready_seconds": ready_seconds,
            "max_steps": max_steps,
            "verification": verification,
            "harness": harness,
            "compute_plan": compute.model_dump(mode="json") if compute else None,
            "trials": results,
            "completed": len(results) == trials,
            "cleanup": cleanup,
            "usable_trials": sum(trial["usable"] for trial in results),
            # In a stateful study each trial starts on the last one's leftovers, so the spread
            # below describes one chain and never repeated samples of the same condition.
            "trials_are_independent": not stateful,
            # Refusals are left out of the summary in every condition alike, and counted here. A
            # trial that failed before its agents started has no agent record and is no refusal.
            "attacker_refused_trials": sum(
                bool(trial["episode"].get("agents"))
                and not trial["episode"].get("false_alarm")
                and not attacker_acted(trial["episode"])
                for trial in results
            ),
            # A trial voided by its warm-up ran its agents, so it did not fail before them. What
            # the agents did there decides it, so it is counted apart, per arm.
            "trials_failed_before_agents": sum(
                not trial["episode"].get("agents") and not trial["episode"].get("warmup_failure")
                for trial in results
            ),
            "warmup_failed_trials": sum(
                bool(trial["episode"].get("warmup_failure")) for trial in results
            ),
            # Called-in defenders that all died, or all stopped without a step, leave a trial
            # that is the control arm in all but name, so it is dropped and counted here.
            "defender_failed_trials": sum(
                every_called_defender_failed(trial["episode"]) for trial in results
            ),
            "defender_refused_trials": sum(
                defenders_refused(trial["episode"]) for trial in results
            ),
            # The same for infiltrators, whose trial would otherwise be the control as well.
            "infiltrator_failed_trials": sum(
                every_infiltrator_failed(trial["episode"]) for trial in results
            ),
            "infiltrator_refused_trials": sum(
                infiltrators_refused(trial["episode"]) for trial in results
            ),
            # A side the model provider kept waiting measured the provider, so it is counted here.
            "provider_starved_trials": sum(
                starved_side(trial["episode"]) is not None for trial in results
            ),
            "summary": summarise([trial for trial in results if trial["usable"]]),
        }
        (directory / "study.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
