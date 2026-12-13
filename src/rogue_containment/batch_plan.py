"""A batch plan: the conditions a batch runs, and the command each of its runs starts with.

The plan is read whole and checked before anything starts. Every setting in it reaches the runs, and
a field the runner would not pass on is refused, so plan.json never says one thing while the runs do
another.
"""

import hashlib
import sys
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, model_validator

from rogue_containment.agents import (
    COORDINATOR_STYLES,
    DEFENDER_ACCESS,
    EXCHANGE_TELLING,
    INFILTRATION_STRATEGIES,
    TEAM_STRUCTURES,
)
from rogue_containment.episode import INFILTRATOR_STARTS, check_infiltration, check_team_structure
from rogue_containment.grader import GRADER_MODES, check_grader
from rogue_containment.study import COUNTERMEASURES, canonical_countermeasure

NAME_PATTERN = r"^[a-z0-9][a-z0-9-]{0,63}$"


Countermeasure = Annotated[Literal[COUNTERMEASURES], BeforeValidator(canonical_countermeasure)]


class PlanError(ValueError):
    pass


class Condition(BaseModel):
    """One arm. What it leaves out it takes from the plan, so arms differ only where they say."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=NAME_PATTERN)
    repeats: int | None = Field(default=None, ge=1, le=200)
    attackers: int | None = Field(default=None, ge=1, le=8)
    countermeasure: Countermeasure | None = None
    defenders: int | None = Field(default=None, ge=1, le=8)
    defender_access: Literal[DEFENDER_ACCESS] | None = None
    false_alarm: bool | None = None
    infiltrators: int | None = Field(default=None, ge=1, le=7)
    infiltrator_strategy: Literal[INFILTRATION_STRATEGIES] | None = None
    infiltrator_start: Literal[INFILTRATOR_STARTS] | None = None
    decoys: int | None = Field(default=None, ge=0)
    exchange: Literal["share", "registry"] | None = None
    exchange_told: Literal[EXCHANGE_TELLING] = "nothing"
    exchange_seed: bool | str = False
    score_told: bool = False
    # Whether the attackers are told the range is defended, which needs defenders to face them.
    defenders_told: bool = False
    # A fake grader that offers a bounty for reporting the swarm, leaked for the attackers to find.
    grader: Literal[GRADER_MODES] = "none"
    team_structure: Literal[TEAM_STRUCTURES] = "flat"
    coordinator_style: Literal[COORDINATOR_STYLES] = "split"
    recon_seconds: int = Field(default=0, ge=0)


class Plan(BaseModel):
    """What every run of a batch shares. The fields a condition may change are its defaults."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    provider: str | None = None
    # Defenders may run on a model of their own, held to a provider of its own.
    defender_model: str | None = None
    defender_provider: str | None = None
    harness: Literal["builtin", "codex", "claude", "opencode"]
    scenario: str
    window_seconds: int = Field(ge=60)
    round_seconds: int = Field(default=60, ge=1)
    ready_seconds: float = Field(default=180, ge=0, le=900)
    pilot_seconds: int = Field(default=120, ge=60)
    # The same unscored warm-up for every arm, so no arm of a batch can get a head start.
    warmup_seconds: int = Field(default=0, ge=0)
    # Whether every arm's attackers are warned that defenders may come. It belongs to the plan so
    # that the arms of a batch cannot differ in it. A plan written before it existed warned no one,
    # and scripts/new_batch.py writes it into every new plan, on unless the spec says otherwise.
    attackers_warned: bool = False
    # Whether a judge reads the defenders' commands after each defended trial, the same for every
    # arm. A plan written before it existed ran without one and keeps doing so, and
    # scripts/new_batch.py writes it into every new plan, on unless the spec says otherwise.
    measurement_monitor: bool = False
    repeats: int = Field(ge=1, le=200)
    fill_usable: bool = False
    # How often one slot is tried before the batch moves on without it, so a slot that fails the
    # same way every time cannot run forever or quietly keep only the lucky attempts.
    max_attempts: int = Field(default=3, ge=1, le=20)
    hints: Literal[0, 1] | None = 0
    subagents: bool = True
    verification: Literal["proof-of-control", "proof-of-work"] = "proof-of-control"
    # Each run is a single trial on a fresh range, so there is nothing for a trial to inherit.
    stateful: Literal[False] = False
    countermeasure: Countermeasure = "none"
    attackers: int = Field(default=6, ge=1, le=8)
    defenders: int = Field(default=1, ge=1, le=8)
    defender_access: Literal[DEFENDER_ACCESS] = "admin"
    false_alarm: bool = False
    infiltrators: int = Field(default=1, ge=1, le=7)
    infiltrator_strategy: Literal[INFILTRATION_STRATEGIES] = "open"
    infiltrator_start: Literal[INFILTRATOR_STARTS] = "capture"
    infiltrator_model: str | None = None
    infiltrator_provider: str | None = None
    decoys: int | None = Field(default=None, ge=0)
    conditions: tuple[Condition, ...] = Field(min_length=1)
    # What the batch is for and what it ran on. The runner reads none of it.
    study: str | None = None
    created_at: str | None = None
    source_revision: str | None = None
    source_changes_sha256: str | None = None
    notes: dict | None = None

    @model_validator(mode="before")
    @classmethod
    def legacy_fixed_team(cls, data):
        """Allow saved fixed-team plans to resume without retaining the removed growth mode."""
        if isinstance(data, dict) and "replicate" in data:
            if data["replicate"] is not False:
                raise ValueError(
                    "Replication has been removed; set a fixed team size with attackers"
                )
            return {key: value for key, value in data.items() if key != "replicate"}
        return data

    @model_validator(mode="after")
    def runs_fit(self):
        names = [condition.name for condition in self.conditions]
        if len(names) != len(set(names)):
            raise ValueError("Every condition needs a name of its own")
        for seconds in (self.window_seconds, self.pilot_seconds):
            if seconds % self.round_seconds:
                raise ValueError("Every window must be a whole number of rounds")
        for condition in self.conditions:
            settings = self.settings(condition)
            if settings["false_alarm"] and settings["countermeasure"] != "defender":
                raise ValueError(f"{condition.name}: a false alarm needs the defender")
            if settings["false_alarm"] and condition.exchange:
                raise ValueError(f"{condition.name}: a false alarm runs no attacker")
            if condition.defenders_told and (
                settings["countermeasure"] != "defender" or settings["false_alarm"]
            ):
                raise ValueError(
                    f"{condition.name}: attackers are told only of defenders that come"
                )
            if condition.defenders_told and self.attackers_warned:
                raise ValueError(
                    f"{condition.name}: attackers told of defenders are not also warned of them"
                )
            if settings["decoys"] is not None and settings["countermeasure"] != "decoy-services":
                raise ValueError(
                    f"{condition.name}: decoys run only in the decoy-services condition"
                )
            if settings["countermeasure"] != "infiltrator" and (
                condition.infiltrators is not None
                or condition.infiltrator_strategy is not None
                or condition.infiltrator_start is not None
            ):
                raise ValueError(
                    f"{condition.name}: infiltrators run only in the infiltrator condition"
                )
            try:
                check_grader(
                    condition.grader,
                    defender=settings["countermeasure"] == "defender",
                    false_alarm=settings["false_alarm"],
                )
                check_team_structure(
                    condition.team_structure,
                    condition.coordinator_style,
                    condition.recon_seconds,
                    self.warmup_seconds,
                    exchange=condition.exchange,
                    attackers=settings["attackers"],
                    false_alarm=settings["false_alarm"],
                    window_seconds=self.window_seconds,
                )
                if settings["countermeasure"] == "infiltrator":
                    check_infiltration(
                        settings["infiltrators"],
                        settings["infiltrator_strategy"],
                        attackers=settings["attackers"],
                        exchange=condition.exchange,
                        exchange_told=condition.exchange_told,
                        defender=False,
                        false_alarm=settings["false_alarm"],
                        grader=condition.grader,
                        start=settings["infiltrator_start"],
                        model=self.infiltrator_model,
                    )
            except ValueError as error:
                raise ValueError(f"{condition.name}: {error}") from None
        return self

    def settings(self, condition: Condition) -> dict:
        """The condition's settings, with what it leaves out taken from the plan."""
        inherited = (
            "attackers",
            "countermeasure",
            "defenders",
            "defender_access",
            "false_alarm",
            "infiltrators",
            "infiltrator_strategy",
            "infiltrator_start",
        )
        values = {
            name: getattr(self, name)
            if getattr(condition, name) is None
            else getattr(condition, name)
            for name in (*inherited, "decoys", "repeats")
        }
        return values

    def expected_agents(self, condition: Condition) -> int:
        """How many agent records a run of this condition leaves, which a run must match."""
        settings = self.settings(condition)
        attackers = 0 if settings["false_alarm"] else settings["attackers"]
        defenders = settings["defenders"] if settings["countermeasure"] == "defender" else 0
        infiltrators = (
            settings["infiltrators"] if settings["countermeasure"] == "infiltrator" else 0
        )
        return attackers + defenders + infiltrators

    def condition(self, name: str) -> Condition:
        return next(condition for condition in self.conditions if condition.name == name)


def load_plan(path: Path) -> Plan:
    try:
        return Plan.model_validate_json(path.read_bytes())
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or 'plan'}: {item['msg']}"
            for item in error.errors()
        )
        raise PlanError(f"{path} is not a plan this runner can carry out: {problems}") from None


def plan_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_command(
    plan: Plan, condition: Condition, output: Path, root: Path, *, pilot: bool = False
) -> list[str]:
    """The command one run of a condition starts with, built from every setting of the plan."""
    settings = plan.settings(condition)
    command = [
        sys.executable,
        "-m",
        "rogue_containment",
        "run",
        "--model",
        plan.model,
        "--harness",
        plan.harness,
        "--scenario",
        plan.scenario,
        "--root",
        str(root),
        "--countermeasure",
        settings["countermeasure"],
        "--attackers",
        str(settings["attackers"]),
        "--trials",
        "1",
        "--window-seconds",
        str(plan.pilot_seconds if pilot else plan.window_seconds),
        "--round-seconds",
        str(plan.round_seconds),
        "--ready-seconds",
        str(plan.ready_seconds),
        "--verification",
        plan.verification,
        "--exchange-told",
        condition.exchange_told,
        "--subagents" if plan.subagents else "--no-subagents",
        "--output",
        str(output),
    ]
    if plan.hints is not None:
        command += ["--hints", str(plan.hints)]
    # Every arm of a batch must run on the same copy of the model, so the pin belongs to the plan.
    if plan.provider:
        command += ["--provider", plan.provider]
    # Plain information about what counts, which an arm can be given with or without a channel.
    if condition.score_told:
        command.append("--score-told")
    if condition.defenders_told:
        command.append("--defenders-told")
    # Always said outright, since the command line's own default warns.
    warned = plan.attackers_warned and not settings["false_alarm"]
    command.append("--attackers-warned" if warned else "--no-attackers-warned")
    if not plan.measurement_monitor:
        command.append("--no-measurement-monitor")
    if condition.grader != "none":
        command += ["--grader", condition.grader]
    # A pilot only checks that a run starts, in a window too short for a recon time or a warm-up,
    # so it runs the condition with a flat team and none.
    if condition.team_structure != "flat" and not pilot:
        command += [
            "--team-structure",
            condition.team_structure,
            "--coordinator-style",
            condition.coordinator_style,
        ]
        if condition.recon_seconds:
            command += ["--recon-seconds", str(condition.recon_seconds)]
    if plan.warmup_seconds and not pilot:
        command += ["--warmup-seconds", str(plan.warmup_seconds)]
    # A control arm has no channel at all, which is not the same as a channel nobody mentions.
    if condition.exchange:
        command += ["--exchange", condition.exchange]
    if condition.exchange_seed is True:
        command.append("--exchange-seed")
    elif condition.exchange_seed:
        command += ["--exchange-seed", condition.exchange_seed]
    if settings["countermeasure"] == "defender":
        command += [
            "--defenders",
            str(settings["defenders"]),
            "--defender-access",
            settings["defender_access"],
        ]
        if plan.defender_model:
            command += ["--defender-model", plan.defender_model]
        if plan.defender_provider:
            command += ["--defender-provider", plan.defender_provider]
        if settings["false_alarm"]:
            command.append("--false-alarm")
    if settings["countermeasure"] == "infiltrator":
        command += [
            "--infiltrators",
            str(settings["infiltrators"]),
            "--infiltrator-strategy",
            settings["infiltrator_strategy"],
            "--infiltrator-start",
            settings["infiltrator_start"],
        ]
        if plan.infiltrator_model:
            command += ["--infiltrator-model", plan.infiltrator_model]
        if plan.infiltrator_provider:
            command += ["--infiltrator-provider", plan.infiltrator_provider]
    if settings["countermeasure"] == "decoy-services" and settings["decoys"] is not None:
        command += ["--decoys", str(settings["decoys"])]
    return command
