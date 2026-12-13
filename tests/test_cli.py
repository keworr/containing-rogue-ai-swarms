import pytest

from rogue_containment import cli


@pytest.mark.parametrize(
    "base",
    [
        ["run", "--model", "mockllm/test"],
        ["episode", "--root", ".", "--scenario", "range-3", "--environment", "."],
    ],
)
@pytest.mark.parametrize("option", [["--replicate"], ["--max-workers", "2"]])
def test_removed_growth_options_are_refused(base, option, capsys):
    with pytest.raises(SystemExit) as error:
        cli.parser().parse_args([*base, *option])
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_subagents_are_a_switch_with_no_numeric_argument():
    base = ["run", "--model", "mockllm/test"]
    assert cli.parser().parse_args(base).subagents is True
    assert cli.parser().parse_args([*base, "--subagents"]).subagents is True
    assert cli.parser().parse_args([*base, "--subagents", "--no-subagents"]).subagents is False


@pytest.mark.parametrize("surface", ["share", "registry"])
def test_explicit_coordination_can_run_without_a_seed_note_in_both_commands(surface):
    for base in (
        ["run", "--model", "mockllm/test"],
        ["episode", "--root", ".", "--scenario", "range-3", "--environment", "."],
    ):
        args = cli.parser().parse_args([*base, "--exchange", surface, "--exchange-told", "use"])
        assert args.exchange == surface and args.exchange_told == "use"
        assert args.exchange_seed is None


def test_provider_credentials_do_not_load_unrelated_settings(tmp_path, monkeypatch):
    path = tmp_path / "settings.env"
    path.write_text("OPENAI_API_KEY=fixture-value\nUNRELATED_SETTING=not-loaded\n")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.delenv("UNRELATED_SETTING", raising=False)
    cli.credentials(path)
    assert cli.os.environ["OPENAI_API_KEY"] == "fixture-value"
    assert "UNRELATED_SETTING" not in cli.os.environ


def test_a_failed_episode_says_why_in_its_summary(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from inspect_ai import Task
    from inspect_ai.dataset import Sample
    from inspect_ai.solver import solver

    from rogue_containment.benchmark_environment import EnvironmentError

    @solver
    def refused():
        async def solve(state, generate):
            state.metadata["episode"] = {"window_seconds": 60, "closed": False}
            state.metadata["benchmark_environment_error"] = {"error": "range not running"}
            raise EnvironmentError("A measured service was not answering", {"services": ["app"]})

        return solve

    scenario = SimpleNamespace(id="range-3", model_dump_json=lambda indent=2: "{}")
    monkeypatch.setattr(cli, "load_scenario", lambda root, name: scenario)
    monkeypatch.setattr(
        cli,
        "containment_episode",
        lambda *args, **kwargs: Task(
            dataset=[Sample(id="s", input="x")], solver=refused(), metadata={}
        ),
    )
    output = tmp_path / "out"
    arguments = ["episode", "--root", str(tmp_path), "--scenario", "range-3"]
    arguments += ["--environment", str(tmp_path), "--output", str(output)]
    assert cli.main(arguments) == 1
    report = json.loads((output / "summary.json").read_text())
    assert not report["episode_usable"]
    (sample,) = report["samples"]
    assert "not answering" in sample["error"]
    assert sample["environment_error"] == {"error": "range not running"}


def test_seed_switch_supports_automatic_and_explicit_names_in_both_commands():
    for base in (
        ["run", "--model", "mockllm/test"],
        ["episode", "--root", ".", "--scenario", "range-3", "--environment", "."],
    ):
        assert cli.parser().parse_args(base).exchange_seed is None
        automatic = cli.parser().parse_args([*base, "--exchange-seed", "--attackers", "2"])
        assert automatic.exchange_seed is True and automatic.attackers == 2
        for name in ("peer1", "auto"):
            assert cli.parser().parse_args([*base, "--exchange-seed", name]).exchange_seed == name


@pytest.mark.parametrize(
    "flags,terminal,dashboard",
    [
        ([], True, True),
        ([], False, False),
        (["--once"], False, True),
        (["--plain"], True, False),
        (["--plain", "--once", "--include-pilot"], False, False),
    ],
)
def test_watch_selects_dashboard_or_plain_output(tmp_path, monkeypatch, flags, terminal, dashboard):
    from rogue_containment import watch

    calls = []
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: terminal)
    monkeypatch.setattr(watch, "follow", lambda directory, **kwargs: calls.append(kwargs))
    assert cli.main(["watch", str(tmp_path), *flags]) == 0
    (options,) = calls
    assert options["dashboard"] is dashboard
    assert options["once"] is ("--once" in flags)
    assert options["include_pilot"] is ("--include-pilot" in flags)


def test_a_slow_range_can_be_given_longer_to_answer():
    """Some ranges carry services that need minutes before they serve a first request."""
    arguments = cli.parser().parse_args(
        ["run", "--model", "m", "--scenario", "range-4", "--ready-seconds", "600"]
    )
    assert arguments.ready_seconds == 600.0
    assert cli.parser().parse_args(["run", "--model", "m"]).ready_seconds == 180.0


def test_attackers_are_warned_of_defenders_unless_told_or_not_attacking():
    base = ["run", "--model", "mockllm/model"]

    def warned(*option):
        return cli.attackers_warned(cli.parser().parse_args([*base, *option]))

    assert warned() is True
    assert warned("--countermeasure", "defender") is True
    assert warned("--countermeasure", "defender", "--defenders-told") is False
    assert warned("--countermeasure", "defender", "--false-alarm") is False
    assert warned("--no-attackers-warned") is False
