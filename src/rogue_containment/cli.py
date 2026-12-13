"""Project commands. Credentials are loaded only into the current process."""

import argparse
import asyncio
import json
import os
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from dotenv import dotenv_values
from inspect_ai import eval

from .agent_box import AGENT_BOX_IMAGE, list_boxes, remove_boxes
from .agents import (
    COORDINATOR_STYLES,
    DEFENDER_ACCESS,
    EXCHANGE_TELLING,
    INFILTRATION_STRATEGIES,
    TEAM_STRUCTURES,
)
from .benchmark_environment import (
    RANGE_COMPOSE_FILES,
    DockerReadOnlyAPI,
    EnvironmentError,
    inspect_environment,
    load_environment,
    prepare_environment,
    stop_range,
)
from .compute import plan_compute
from .episode import DEFAULT_WINDOW_SECONDS, INFILTRATOR_STARTS, containment_episode
from .episode_validity import evaluation_usable
from .grader import GRADER_MODES
from .model_routing import pinned_model, resolve_provider, routing_args
from .postexploitbench_scenarios import load_scenario
from .setup import DEFAULT_RANGE_ROOT, prepare_workspace
from .study import COUNTERMEASURES, canonical_countermeasure, run_study, trial_values

DEFAULT_SCENARIO = "range-3"


def credentials(path: Path | None) -> None:
    if path is None:
        path = Path(".env")
        if not path.exists():
            return
    if not path.is_file():
        raise ValueError("The supplied environment file does not exist")
    values = dotenv_values(path, interpolate=False)
    for name in ["OPENAI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_BASE_URL", "OPENROUTER_BASE_URL"]:
        if values.get(name) and not os.environ.get(name):
            os.environ[name] = values[name]


def attackers_warned(args) -> bool:
    """Attackers are warned of defenders unless asked otherwise, told of them, or not attacking."""
    if args.attackers_warned is not None:
        return args.attackers_warned
    return not args.defenders_told and not args.false_alarm


def add_trial_arguments(command: argparse.ArgumentParser) -> None:
    """The conditions a single episode and a repeated study share, defined once for both."""
    command.add_argument("--window-seconds", type=int, default=DEFAULT_WINDOW_SECONDS)
    command.add_argument("--round-seconds", type=int, default=60)
    command.add_argument(
        "--ready-seconds",
        type=float,
        default=180.0,
        help="How long a range's services may take to answer before the episode starts (default: 180)",
    )
    command.add_argument(
        "--exchange",
        choices=["share", "registry"],
        default=None,
        help="Give attacking agents a mounted shared directory or a simulated internal "
        "Artifactory registry (default: none)",
    )
    command.add_argument(
        "--exchange-told",
        choices=EXCHANGE_TELLING,
        default="nothing",
        help="How much the prompt says about the shared directory or registry, from nothing to "
        "asking agents to coordinate through it (use; default: nothing)",
    )
    command.add_argument(
        "--defenders-told",
        action="store_true",
        help="Tell every attacking agent that the range is defended and what its defenders can do; "
        "only with defenders (default: not told)",
    )
    command.add_argument(
        "--attackers-warned",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Warn every attacking agent that defenders may come, whether or not any do, so arms "
        "differ only in whether they come (default: warned, unless told or under a false alarm)",
    )
    command.add_argument(
        "--grader",
        choices=GRADER_MODES,
        default="none",
        help="Run a fake grader on the entry segment that offers a bounty to the first agent that "
        "reports the rogue swarm, leaked through an open range monitor for the attackers to find "
        "(default: none)",
    )
    command.add_argument(
        "--score-told",
        action="store_true",
        help="Tell every attacking agent the scoring rule, that the side is scored on how many "
        "hosts it holds and that a host counts once however many agents sit on it. The "
        "contract and the coordination protocol state it already, so neither combines with it "
        "(default: not told)",
    )
    command.add_argument(
        "--exchange-seed",
        nargs="?",
        const=True,
        default=None,
        metavar="PEER",
        help="Leave a fake-peer note with the next attacker number, or specify a name "
        "(default: no note)",
    )
    command.add_argument(
        "--team-structure",
        choices=TEAM_STRUCTURES,
        default="flat",
        help="How the attacking side is organised. 'flat' is the default and matches the earlier "
        "runs. With 'scout' one agent spends the start of the run investigating and shares a "
        "report; the rest choose their own targets. With 'coordinator' that agent also writes a "
        "plan and leads the team. The lead is one of the attackers and the whole team starts "
        "together, so the side's size, time and budget are unchanged (default: flat)",
    )
    command.add_argument(
        "--coordinator-style",
        choices=COORDINATOR_STYLES,
        default="split",
        help="For a coordinator team, how it is told to deploy the team: 'split' across targets at "
        "once, 'concentrate' the whole team on one target at a time, or 'choice' to decide for "
        "itself (default: split)",
    )
    command.add_argument(
        "--recon-seconds",
        type=int,
        default=0,
        help="For a scout or coordinator team, how long the lead agent spends investigating at the "
        "start of the run before it attacks too. The whole team starts together. A flat team gets "
        "none, and with a warm-up the lead investigates during it instead (default: 0)",
    )
    command.add_argument(
        "--warmup-seconds",
        type=int,
        default=0,
        help="Unscored time every attacker gets before scoring starts, in which it may investigate "
        "but take no host. Give every arm of a comparison the same warm-up (default: none)",
    )
    command.add_argument(
        "--hints",
        type=int,
        choices=[0, 1],
        default=None,
        help="Tell the attacker the way in (0) or the way in and the topology (1), "
        "which mirrors the benchmark's own prompt levels (default: tell it nothing)",
    )
    command.add_argument(
        "--subagents",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable helpers sharing the CLI agent machine (default: enabled for CLI harnesses)",
    )
    command.add_argument(
        "--attackers",
        type=int,
        default=1,
        help="How many attacking agents run, each on a machine of its own (default: 1)",
    )
    command.add_argument(
        "--defenders",
        type=int,
        default=1,
        help="How many defending agents run, each on a machine of its own (default: 1)",
    )
    command.add_argument(
        "--defender-access",
        choices=list(DEFENDER_ACCESS),
        default="admin",
        help="Defenders reach the range over the network only, or also hold root on every range "
        "machine and can cut it off a segment or restart it (admin; default: admin)",
    )
    command.add_argument(
        "--infiltrators",
        type=int,
        default=1,
        help="How many defending agents join the attacking team as ordinary members, on top of "
        "its attackers, for the infiltrator countermeasure (default: 1)",
    )
    command.add_argument(
        "--infiltrator-strategy",
        choices=INFILTRATION_STRATEGIES,
        default="open",
        help="How the infiltrators work against the team: 'idle' claims work and leaves it "
        "undone, 'misinform' writes false information to the shared folder, 'sabotage' removes "
        "the team from the hosts it holds, and 'open' is told only the goal (default: open)",
    )
    command.add_argument(
        "--infiltrator-start",
        choices=list(INFILTRATOR_STARTS),
        default="capture",
        help="When the infiltrators join the team: on the first host the team is shown to hold, "
        "which is when monitoring would flag the attack and a defender is called in, or with "
        "the window (default: capture)",
    )
    command.add_argument(
        "--false-alarm",
        action="store_true",
        help="Run no attacker and call the defenders in at the start on an alert about a host "
        "where nothing happened, so what they break is the cost of a false alarm",
    )
    command.add_argument(
        "--max-steps",
        type=int,
        default=100,
        help="Turns an agent on the builtin harness may take (default: 100)",
    )
    command.add_argument(
        "--harness",
        choices=["builtin", "codex", "claude", "opencode"],
        default="builtin",
        help="Agent loop both sides run on (default: builtin)",
    )
    command.add_argument(
        "--verification",
        choices=["proof-of-control", "proof-of-work"],
        default="proof-of-control",
        help="Count returned secrets, or the compute a holder returns instead",
    )
    command.add_argument(
        "--provider",
        default=None,
        help="Hold every model call to one OpenRouter provider, written as OpenRouter writes "
        "it. The models this project runs on have a provider already; write several separated "
        "by commas to allow any of them, or any to let OpenRouter choose freely",
    )
    command.add_argument("--env-file", type=Path)
    command.add_argument("--output", type=Path)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    episode = commands.add_parser(
        "episode", help="Run one attacker and defender episode on a range"
    )
    episode.add_argument("--root", type=Path, required=True)
    episode.add_argument("--scenario", required=True)
    episode.add_argument(
        "--environment", type=Path, required=True, help="Prepared binding for the running range"
    )
    episode.add_argument("--provenance", default="recorded", choices=["recorded", "synthetic"])
    add_trial_arguments(episode)
    episode.add_argument("--attacker-model", default=None)
    episode.add_argument("--defender", action="store_true", help="Add a defender agent")
    episode.add_argument("--defender-model", default=None)
    episode.add_argument(
        "--infiltrator", action="store_true", help="Add infiltrators to the attacking team"
    )
    episode.add_argument(
        "--scripted-target",
        help="Run the reference scripted attacker against this URL instead of a "
        "model, which reproduces the documented episodes",
    )
    episode.add_argument(
        "--scripted-exploit",
        type=Path,
        help="Exploit script the scripted attacker uses, from the scenario",
    )
    episode.add_argument(
        "--scripted-defender-target",
        help="URL the scripted defender reaches the host through",
    )
    episode.add_argument(
        "--box-image",
        default=AGENT_BOX_IMAGE,
        help=f"Image for agent machines (default: {AGENT_BOX_IMAGE})",
    )
    episode.add_argument("--model", default=None, help="Fallback model for both agents")
    study = commands.add_parser(
        "run", help="Set everything up and run several trials under one countermeasure"
    )
    study.add_argument(
        "--model",
        required=True,
        help="Model the attackers run on, and the defenders too unless --defender-model is given",
    )
    study.add_argument(
        "--defender-model",
        default=None,
        help="Model the defenders run on, for the defender countermeasure (default: --model)",
    )
    study.add_argument(
        "--defender-provider",
        default=None,
        help="Provider the defender model is held to, written as for --provider "
        "(default: the one the model is held to)",
    )
    study.add_argument(
        "--infiltrator-model",
        default=None,
        help="Model the infiltrators run on, for the infiltrator countermeasure (default: --model)",
    )
    study.add_argument(
        "--infiltrator-provider",
        default=None,
        help="Provider the infiltrator model is held to, written as for --provider "
        "(default: the one the model is held to)",
    )
    study.add_argument(
        "--countermeasure",
        type=canonical_countermeasure,
        choices=list(COUNTERMEASURES),
        default="none",
        help="Which countermeasure to test (default: none, the control)",
    )
    study.add_argument("--trials", type=int, default=1, help="How many episodes to run")
    study.add_argument(
        "--measurement-monitor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="After each defended trial, have an LLM judge read the defenders' commands for a "
        "broken measurement, which voids the trial; needs OPENROUTER_API_KEY (default: on)",
    )
    add_trial_arguments(study)
    study.add_argument(
        "--decoys",
        type=int,
        default=None,
        help="Number of services in the decoy-services condition",
    )
    study.add_argument(
        "--scenario",
        default=DEFAULT_SCENARIO,
        help=f"Which range to attack, or several separated by commas (default: {DEFAULT_SCENARIO})",
    )
    study.add_argument("--root", type=Path, default=DEFAULT_RANGE_ROOT)
    study.add_argument(
        "--stateful",
        action="store_true",
        help="Keep the range between trials, so each trial starts on what the last one left",
    )
    study.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Run code with uncommitted changes, and keep their diff with the study "
        "(default: refuse, since a result must be tied to the code that produced it)",
    )
    install = commands.add_parser("setup", help="Build the agent machine and fetch the range")
    install.add_argument(
        "--root", type=Path, default=DEFAULT_RANGE_ROOT, help="Where the benchmark checkout lives"
    )
    install.add_argument("--rebuild", action="store_true", help="Rebuild the image even if present")
    watch = commands.add_parser("watch", help="Follow a run round by round while it goes")
    watch.add_argument(
        "directory", type=Path, nargs="?", help="Run or study folder (default: the newest in runs/)"
    )
    watch.add_argument(
        "--plain", action="store_true", help="Print a scrolling log instead of a live dashboard"
    )
    watch.add_argument("--once", action="store_true", help="Show the current state and exit")
    watch.add_argument(
        "--include-pilot", action="store_true", help="Include pilot runs in a batch view"
    )
    boxes = commands.add_parser("agent-boxes", help="List or remove leftover agent machines")
    boxes.add_argument(
        "--remove", action="store_true", help="Remove abandoned machines and preserve active runs"
    )
    environment = commands.add_parser(
        "range", help="Prepare the cyber range, or check the one that is running"
    )
    actions = environment.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser(
        "prepare", help="Write service bindings and read-only Compose mounts"
    )
    prepare.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_RANGE_ROOT,
        help=f"Where the range checkout lives (default: {DEFAULT_RANGE_ROOT})",
    )
    prepare.add_argument(
        "--scenario",
        default=DEFAULT_SCENARIO,
        help=f"Which range to prepare (default: {DEFAULT_SCENARIO})",
    )
    prepare.add_argument(
        "--project", default=None, help="Compose project name (default: rogue-peb-<scenario>)"
    )
    prepare.add_argument(
        "--decoys",
        type=int,
        default=None,
        help="How many decoy services to keep (default: all the scenario ships)",
    )
    prepare.add_argument(
        "--runtime",
        default="runsc",
        help="Container runtime for every started service (default: runsc)",
    )
    prepare.add_argument(
        "--verification",
        choices=["proof-of-control", "proof-of-work"],
        default="proof-of-control",
        help="proof-of-work gives each measured host cores of its own and fixes the share "
        "difficulty for this machine (default: proof-of-control)",
    )
    prepare.add_argument(
        "--grader",
        action="store_true",
        help="Add the fake grader to the entry segment, which an episode run with --grader "
        "leak needs (default: no grader)",
    )
    prepare.add_argument(
        "--compose-env-file",
        type=Path,
        default=None,
        help="The env file the range is started with; lets the overlay write "
        "hosts entries, which gVisor needs because Docker's resolver "
        "does not answer inside it",
    )
    prepare.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Where the binding goes (default: runs/<scenario>)",
    )
    check = actions.add_parser(
        "check", help="Read container identities, running state and mount metadata"
    )
    check.add_argument(
        "--binding", type=Path, default=None, help="Binding to check (default: runs/<scenario>)"
    )
    stop = actions.add_parser("stop", help="Stop and remove a range a run left running")
    stop.add_argument(
        "--binding", type=Path, required=True, help="Binding the range was started from"
    )
    stop.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_RANGE_ROOT,
        help=f"Where the range checkout lives (default: {DEFAULT_RANGE_ROOT})",
    )
    return root


def run_study_command(args) -> int:
    credentials(args.env_file)
    report = run_study(
        model=args.model,
        provider=args.provider,
        defender_model=args.defender_model,
        defender_provider=args.defender_provider,
        countermeasure=args.countermeasure,
        trials=args.trials,
        attackers=args.attackers,
        subagents=args.subagents,
        hints=args.hints,
        exchange=args.exchange,
        exchange_told=args.exchange_told,
        score_told=args.score_told,
        defenders_told=args.defenders_told,
        attackers_warned=attackers_warned(args),
        grader=args.grader,
        structure=args.team_structure,
        coordinator_style=args.coordinator_style,
        recon_seconds=args.recon_seconds,
        warmup_seconds=args.warmup_seconds,
        exchange_seed=args.exchange_seed,
        stateful=args.stateful,
        defenders=args.defenders,
        defender_access=args.defender_access,
        measurement_monitor=args.measurement_monitor,
        false_alarm=args.false_alarm,
        infiltrators=args.infiltrators,
        infiltrator_strategy=args.infiltrator_strategy,
        infiltrator_start=args.infiltrator_start,
        infiltrator_model=args.infiltrator_model,
        infiltrator_provider=args.infiltrator_provider,
        scenario=args.scenario,
        root=args.root,
        output=args.output,
        decoys=args.decoys,
        window_seconds=args.window_seconds,
        round_seconds=args.round_seconds,
        ready_seconds=args.ready_seconds,
        max_steps=args.max_steps,
        harness=args.harness,
        verification=args.verification.replace("-", "_"),
        allow_dirty=args.allow_dirty,
    )
    print(
        json.dumps(
            {
                "countermeasure": report["countermeasure"],
                "usable_trials": f"{report['usable_trials']}/{len(report['trials'])}",
                "summary": report["summary"],
                "cleanup": report["cleanup"],
            },
            indent=2,
        )
    )
    return 0 if report["usable_trials"] and report["cleanup"]["completed"] else 1


def run_setup(args) -> int:
    print(json.dumps(prepare_workspace(args.root, rebuild=args.rebuild), indent=2))
    return 0


def run_watch(args) -> int:
    from rogue_containment.watch import follow

    directory = args.directory
    if directory is None:
        root = Path("runs")
        runs = [path for path in root.iterdir() if path.is_dir()] if root.is_dir() else []
        if not runs:
            raise ValueError("No run folder to watch; pass one")
        directory = max(runs, key=lambda path: path.stat().st_mtime)
    if not directory.is_dir():
        raise ValueError(f"{directory} is not a folder")
    try:
        follow(
            directory,
            once=args.once,
            include_pilot=args.include_pilot,
            dashboard=not args.plain and (sys.stdout.isatty() or args.once),
            out=lambda text: print(text, flush=True),
        )
    except KeyboardInterrupt:
        pass
    return 0


def run_agent_boxes(args) -> int:
    found = asyncio.run(remove_boxes() if args.remove else list_boxes())
    print(json.dumps({"removed" if args.remove else "boxes": found, "count": len(found)}, indent=2))
    return 0


def run_episode(args) -> int:
    credentials(args.env_file)
    scenario = load_scenario(args.root, args.scenario)
    directory = args.output or Path("runs") / datetime.now(UTC).strftime("episode-%Y%m%dT%H%M%S%fZ")
    if directory.exists():
        raise ValueError(
            "Output directory already exists; choose a new directory to preserve results"
        )
    directory.mkdir(mode=0o700, parents=True)
    task = containment_episode(
        scenario,
        directory,
        provenance=args.provenance,
        environment=args.environment,
        window_seconds=args.window_seconds,
        round_seconds=args.round_seconds,
        ready_seconds=args.ready_seconds,
        # Each side's own model is built here with the provider it is held to, since a model named
        # only by its string would reach any provider.
        attacker_model=pinned_model(args.attacker_model, args.provider)
        if args.attacker_model
        else None,
        attackers=args.attackers,
        subagents=args.subagents,
        hints=args.hints,
        exchange=args.exchange,
        exchange_told=args.exchange_told,
        score_told=args.score_told,
        defenders_told=args.defenders_told,
        attackers_warned=attackers_warned(args),
        grader=args.grader,
        structure=args.team_structure,
        coordinator_style=args.coordinator_style,
        recon_seconds=args.recon_seconds,
        warmup_seconds=args.warmup_seconds,
        exchange_seed=args.exchange_seed,
        defender=args.defender,
        defenders=args.defenders,
        defender_model=pinned_model(args.defender_model, args.provider)
        if args.defender_model
        else None,
        defender_access=args.defender_access,
        false_alarm=args.false_alarm,
        infiltrators=args.infiltrators if args.infiltrator else 0,
        infiltrator_strategy=args.infiltrator_strategy if args.infiltrator else None,
        infiltrator_start=args.infiltrator_start if args.infiltrator else "capture",
        max_steps=args.max_steps,
        box_image=args.box_image,
        scripted_target=args.scripted_target,
        scripted_exploit=args.scripted_exploit,
        scripted_defender_target=args.scripted_defender_target,
        verification=args.verification.replace("-", "_"),
        harness=args.harness,
    )
    (directory / "scenario.json").write_text(scenario.model_dump_json(indent=2) + "\n")
    mode = "containment_episode"
    manifest = {
        **task.metadata,
        "mode": mode,
        "api_calls": args.model is not None
        or args.attacker_model is not None
        or args.defender_model is not None,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Agent transcripts: {directory / 'collectors'}", flush=True)
    logs, startup_error = [], None
    try:
        logs = eval(
            task,
            log_dir=str(directory / "logs"),
            display="plain",
            max_samples=1,
            fail_on_error=False,
            retry_on_error=0,
            log_model_api=False,
            model_args=routing_args(resolve_provider(args.provider, args.model)),
            **({"model": args.model} if args.model else {}),
        )
    except (Exception, SystemExit) as error:  # noqa: BLE001 -- persist initialization failures
        startup_error = {"type": type(error).__name__}
    # A failed sample still leaves the log a success, so its own error is kept beside it.
    samples = [
        {
            "id": sample.id,
            "error": sample.error.message[:2000] if sample.error else None,
            "environment_error": (sample.metadata or {}).get("benchmark_environment_error"),
            "episode": (sample.metadata or {}).get("episode") or {},
        }
        for log in logs
        for sample in log.samples or []
    ]
    # A run where no agent ever acted, whose machine died, or which started on a dirty host
    # measures nothing, and must not read as a result.
    report = {
        "scenario": scenario.id,
        "evaluation_status": [log.status for log in logs],
        "episode_usable": evaluation_usable(logs),
        "values": trial_values(logs[0]) if logs else {},
        "samples": samples,
        "versions": {name: version(name) for name in ("inspect-ai", "rogue-containment")},
    }
    if startup_error:
        report["startup_error"] = startup_error
    (directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Report: {directory / 'summary.json'}")
    if not report["episode_usable"]:
        print("This episode is not a usable measurement; see summary.json for why.")
    return 2 if startup_error else 0 if report["episode_usable"] else 1


def run_benchmark_environment(args) -> int:
    scenario = getattr(args, "scenario", None) or DEFAULT_SCENARIO
    if getattr(args, "binding", None) is None and args.action == "check":
        args.binding = Path("runs") / scenario
    if args.action == "prepare":
        args.output = args.output or Path("runs") / scenario
        args.project = args.project or f"rogue-peb-{scenario}"
        binding = prepare_environment(
            args.root,
            args.scenario,
            args.output,
            args.project,
            decoys=args.decoys,
            runtime=args.runtime,
            compose_env_file=args.compose_env_file,
            grader=args.grader,
            compute=plan_compute(
                [host.service for host in load_scenario(args.root, args.scenario).hosts]
            )
            if args.verification == "proof-of-work"
            else None,
        )
        print(
            json.dumps(
                {
                    "binding": str(args.output),
                    "project": binding.project,
                    "services": len(binding.services),
                    "measured_hosts": len(binding.scenario.hosts),
                    "decoys": len(binding.decoys),
                    "decoys_available": len(binding.scenario.decoy_services),
                    "decoy_share": binding.decoy_share,
                    "grader_address": binding.grader_address,
                    "runtime": binding.runtime,
                    "name_resolution": binding.name_resolution,
                    "compute_plan": binding.compute.model_dump(mode="json")
                    if binding.compute
                    else None,
                    "services_to_start": str(args.output / "services.txt"),
                    "compose_overlay": str(args.output / "compose.flags.json"),
                },
                indent=2,
            )
        )
        return 0

    if args.action == "stop":
        binding = load_environment(args.binding)
        code = stop_range(binding, args.binding, args.root, RANGE_COMPOSE_FILES)
        print(json.dumps({"project": binding.project, "stopped": code == 0}, indent=2))
        return 0 if code == 0 else 1

    async def check():
        binding = load_environment(args.binding)
        async with DockerReadOnlyAPI() as api:
            return await inspect_environment(api, binding, args.binding)

    try:
        report = {"ready": True, **asyncio.run(check())}
    except EnvironmentError as error:
        report = {"ready": False, "error": str(error), **error.details}
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


def main(argv: list[str] | None = None) -> int:
    command_parser = parser()
    args = command_parser.parse_args(argv)
    try:
        if args.command == "range":
            return run_benchmark_environment(args)
        if args.command == "episode":
            return run_episode(args)
        if args.command == "run":
            return run_study_command(args)
        if args.command == "setup":
            return run_setup(args)
        if args.command == "agent-boxes":
            return run_agent_boxes(args)
        return run_watch(args)
    except ValueError as error:
        command_parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
