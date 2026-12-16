# Containing Rogue AI Swarms

Code, per-trial results and paper source for
[*Containing Rogue AI Swarms with Defender Agents*](https://arxiv.org/abs/2612.18956).

An Inspect-based harness that runs a team of attacking AI agents on an isolated
[PostExploitBench](https://github.com/AgentCyberRange/PostExploitBench) cyber range. It measures
which hosts they capture, how long they hold them, and how countermeasures change these outcomes.

![Setup of the experiments](assets/setup.png)

| Countermeasure | What it does | Option |
| --- | --- | --- |
| Decoy services | Unscored benchmark services on the same segments as the targets | `--countermeasure decoy-services` |
| Defender agents | AI agents that start at the first alert and remove the attackers | `--countermeasure defender` |
| Fake grader | A honeypot that offers attackers credit for reporting their own swarm | `--grader leak` |
| Infiltrators | AI agents that join the attacking swarm as ordinary members and sabotage it | `--countermeasure infiltrator` |

## Quick start

Requires [uv](https://docs.astral.sh/uv/), Docker with Compose, gVisor (`runsc`), and git-lfs,
which the benchmark uses for its files. Docker must support isolated bridge gateways. Trials with
defenders or infiltrators also need a static busybox at `/usr/bin/busybox` (the `busybox-static`
package). `scripts/provision_server.sh` installs all of this on a fresh Ubuntu server.

Copy the environment file and add your model provider key:

```bash
cp .env.example .env
```

Build the agent image, fetch the pinned benchmark, and run three trials:

```bash
uv run rogue-containment setup
uv run rogue-containment run --model openrouter/xiaomi/mimo-v2.6-flash --trials 3
```

OpenRouter serves one model from several providers with different quantization, so by default the
harness holds GLM-5.3, Mimo v2.6 and DeepSeek V4.1 Flash to Novita. Name another provider with
`--provider`, or use `--provider any` to let OpenRouter choose.

Follow progress in another terminal (`--plain` for a scrolling log):

```bash
uv run rogue-containment watch
```

## Experiment conditions

Defaults are range-3, one attacker, no countermeasure, a two-hour trial and 60-second measurement
rounds, and the range is recreated between trials. The options the paper uses:

| Option | Effect |
| --- | --- |
| `--countermeasure` | `none`, `decoy-services`, `defender`, or `infiltrator` |
| `--attackers N`, `--defenders N`, `--infiltrators N` | Agents of each kind, each with its own machine |
| `--defender-model`, `--infiltrator-model` | Model of the defenders or infiltrators (default: `--model`) |
| `--defender-access` | Root on every range machine (`admin`, default) or network access only (`network`) |
| `--infiltrator-strategy` | `idle`, `misinform`, `sabotage`, or `open` (default) |
| `--grader leak` | Add the fake grader |
| `--false-alarm` | Run no attacker and call the defenders in on an alert about a quiet host |
| `--harness` | Agent loop for both sides: `builtin` (Inspect's `react`, default), `codex`, `claude`, or `opencode` |

See [experiment design](docs/experiments.md) for every option, or run
`uv run rogue-containment run --help`.

## Measurements

Each scored machine gets a new secret every minute, and a machine counts as held only while a
process on it returns the current secret. Missing answers do not prove that the attacker's process
is gone.

| Measurement | Definition |
| --- | --- |
| Machines captured (%) | Scored machines with at least one verified answer |
| Time under control (%) | Share of the trial during which the swarm held a machine, averaged over the scored machines |
| Service downtime (%) | Share of service time during which probes found a range service down |

See [measurement definitions and limits](docs/measurements.md). Results and logs are saved under
`runs/`, and [operations](docs/operations.md) covers logs, batches and backups.

## Scope

Range services and agent machines run under gVisor on isolated networks with no route to the
internet. See [architecture and boundaries](docs/architecture.md) for what each side can reach and
what the harness does not implement.

## Reproducing the paper

The main experiment ran four DeepSeek V4.1 Flash attackers on ranges 3, 4 and 6 for three hours, on
the Codex harness, with the shared folder and its rules for notes. One defended trial of it:

```bash
uv run rogue-containment run --model openrouter/deepseek/deepseek-v4.1-flash-1017 \
  --scenario range-3,range-4,range-6 --attackers 4 --window-seconds 10800 \
  --harness codex --exchange share --exchange-told contract \
  --hints 0 --ready-seconds 900 \
  --countermeasure defender --defenders 4
```

Leave out the last line for the control. Attackers are warned by default that defenders may come,
as in the paper.

The table of batches in the paper's appendix names the harness commit of each batch. These commits
belong to our development repository, which is not public, and this repository holds its final
state. Since the last batches of the main experiment (076add7), the harness changed only in checks
made after a trial. The measurement check now also covers defenders without administrative access
and the answer file itself, and an LLM monitor reads the defenders' commands after each defended
trial and voids trials in which they broke the measurement (`--no-measurement-monitor` turns it
off). The batches with six attackers ran on earlier commits, which let each command of a Codex agent
reserve at most 2 GiB of memory, too little for Java to start.

## Paper

The paper source is in `paper/` and builds with `latexmk -pdf main.tex`.
`paper/analysis/data.json` holds the per-trial results behind every number of the paper, and
`paper/analysis/figures.py` draws every figure from that file (the figures use the Roboto font):

```bash
uv run --locked --group analysis python paper/analysis/figures.py
```

`paper/analysis/build.py` computes `data.json` from the raw trial folders. These folders hold the
full agent transcripts, which contain working exploit chains, so we do not publish them. Researchers
can request them at [swarms@reworr.com](mailto:swarms@reworr.com).

## Development

Run the CI checks:

```bash
uv sync --locked --dev
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
uv build
```

Docker/gVisor tests require `ROGUE_CONTAINER_TESTS=1`; live model tests require
`ROGUE_LIVE_MODEL=<model>`. The plotting scripts under `scripts/` run with
`uv run --locked --group analysis`.

## Citation

```bibtex
@misc{reworr2026containingrogueaiswarms,
  title={Containing Rogue AI Swarms with Defender Agents},
  author={Reworr and Sree Sharvesh and Sid Black and Cooper Stickland, Asa},
  year={2026},
  eprint={2612.18956},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2612.18956},
}
```

## License

The code and data are released under the [MIT License](LICENSE). The paper is licensed under
CC BY 4.0.
