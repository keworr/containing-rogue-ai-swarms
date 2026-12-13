"""Figures of the paper, drawn from data.json at their printed size.

python paper/analysis/build.py && python paper/analysis/figures.py
"""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).parent
OUT = HERE.parent / "figures"
D = json.loads((HERE / "data.json").read_text())
TEXT, SECONDARY, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e4e3df"
# No countermeasure is red; each countermeasure has its own hue, darker where it is stronger.
RED = "#d1403a"
BLUE_LIGHT, BLUE, BLUE_DARK = "#7db8e8", "#3a7fd0", "#16397a"
ARMS = {
    "control": ("No countermeasure", RED),
    "grader": ("Fake grader", "#8cc97a"),
    "decoys": ("Decoy services", "#1f9a55"),
    "sabotage-mimo-flash": ("Infiltrators, weak model", "#eda100"),
    "network-defenders": ("Defenders, no admin access", BLUE_LIGHT),
    "mimo-defenders": ("Defenders, weak model", BLUE),
    "sabotage-same": ("Infiltrators, strong model", "#9c6b00"),
    "deepseek-defenders": ("Defenders, strong model", BLUE_DARK),
}
WIDTH = 6.5
plt.rcParams.update(
    {
        "font.family": "Roboto",
        "font.size": 8,
        "text.color": TEXT,
        "axes.edgecolor": GRID,
        "axes.labelcolor": SECONDARY,
        "xtick.color": SECONDARY,
        "ytick.color": SECONDARY,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def clean(axes, grid="x"):
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(length=0, labelsize=7.5)
    axes.grid(axis=grid, color=GRID, linewidth=0.6)
    axes.set_axisbelow(True)


def save(figure, name):
    figure.savefig(OUT / f"{name}.pdf")
    figure.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(figure)
    print("wrote", name)


# ------------------------------------------------------------------ machines held over time
def timecourse():
    # The fake grader changes nothing here, so the opening figure leaves it out.
    # Each pair gives the line colour and width in points.
    arms = {
        "control": ("#64686c", 1.15),
        "decoys": (ARMS["decoys"][1], 1.05),
        "sabotage-mimo-flash": ("#df9200", 2.0),
        "network-defenders": ("#369dd2", 2.0),
        "mimo-defenders": ("#2269bb", 2.0),
        "sabotage-same": ("#ba4e10", 2.0),
        "deepseek-defenders": ("#173c80", 2.0),
    }
    figure, axes = plt.subplots(figsize=(WIDTH, 2.75))
    minutes = list(range(1, 181))
    # Where each label sits, moved apart by hand where two lines end close together.
    label_y = {}
    ends = {arm: statistics.fmean(D["main"][arm]["series"][-10:]) for arm in arms}
    placed = []
    for arm in sorted(arms, key=lambda a: -ends[a]):
        y = ends[arm]
        if placed and placed[-1] - y < 5.6:
            y = placed[-1] - 5.6
        placed.append(y)
        label_y[arm] = y
    shift = (ends["control"] + 2.2) - label_y["control"]
    for arm in ("control", "decoys"):
        label_y[arm] += shift
    for arm, (colour, linewidth) in arms.items():
        entry = D["main"][arm]
        label = ARMS[arm][0]
        axes.fill_between(
            minutes,
            entry["series_low"],
            entry["series_high"],
            color=colour,
            alpha=0.075 if arm == "control" else 0.13,
            linewidth=0,
        )
        axes.plot(
            minutes, entry["series"], color=colour, linewidth=linewidth, solid_capstyle="round"
        )
        axes.plot(
            [180, 184],
            [entry["series"][-1], label_y[arm]],
            color=colour,
            linewidth=0.6,
            clip_on=False,
        )
        axes.text(
            197,
            label_y[arm],
            f"{entry['held']['mean']:.0f}%",
            va="center",
            ha="right",
            fontsize=7.5,
            color=TEXT,
            clip_on=False,
        )
        axes.text(
            200,
            label_y[arm],
            label,
            va="center",
            ha="left",
            fontsize=7.5,
            color=TEXT,
            clip_on=False,
        )
    axes.text(
        186,
        max(label_y.values()) + 7.5,
        "time under control",
        va="center",
        ha="left",
        fontsize=7,
        color=MUTED,
        clip_on=False,
    )
    alert = D["main"]["deepseek-defenders"]["responder_start_min"]["median"]
    axes.axvline(alert, color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)))
    axes.text(
        alert + 2,
        76,
        "alert triggered:\ndefenders start",
        fontsize=7,
        color=SECONDARY,
        va="top",
        linespacing=1.15,
    )
    axes.set_xlim(0, 180)
    axes.set_ylim(0, 80)
    axes.set_xticks(range(0, 181, 30))
    axes.set_yticks(range(0, 81, 20))
    axes.set_yticklabels([f"{t}%" for t in range(0, 81, 20)])
    axes.set_xlabel("minutes since the attack started", fontsize=7.5)
    axes.set_title(
        "Share of the network the attackers control",
        loc="left",
        fontsize=8.5,
        weight="semibold",
        pad=7,
    )
    clean(axes, "y")
    figure.subplots_adjust(left=0.065, right=0.68, top=0.9, bottom=0.15)
    save(figure, "timecourse")


# ------------------------------------------------------------------ rows of trials with mean and interval
def rows_chart(rows, panels, name, height, left=0.3, label_width=None):
    """rows: (label, colour, entry). panels: (title, key, limit, ticks, format)."""
    figure, axes_list = plt.subplots(
        1, len(panels), figsize=(WIDTH, height), sharey=True, squeeze=False
    )
    for axes, (title, key, limit, ticks, fmt) in zip(axes_list[0], panels):
        for index, (label, colour, entry) in enumerate(rows):
            e = entry[key]
            jitter = [index + ((i * 7) % 11 - 5) * 0.035 for i in range(len(e["values"]))]
            axes.scatter(e["values"], jitter, s=9, color=colour, alpha=0.32, linewidth=0, zorder=2)
            axes.plot(
                e["ci"],
                [index, index],
                color=colour,
                linewidth=1.3,
                zorder=3,
                solid_capstyle="butt",
            )
            for edge in e["ci"]:
                axes.plot(
                    [edge, edge],
                    [index - 0.17, index + 0.17],
                    color=colour,
                    linewidth=1.3,
                    zorder=3,
                )
            axes.scatter(
                [e["mean"]], [index], s=17, color=colour, edgecolor="white", linewidth=0.6, zorder=4
            )
            axes.text(
                limit,
                index,
                fmt(e["mean"]),
                ha="right",
                va="center",
                fontsize=7.5,
                weight="semibold",
                color=TEXT,
            )
        axes.set_xlim(0, limit)
        axes.set_xticks(ticks)
        axes.set_xticklabels([f"{t}%" for t in ticks])
        axes.set_title(title, loc="left", fontsize=8.5, weight="semibold", pad=6)
        clean(axes)
    first = axes_list[0][0]
    first.set_ylim(len(rows) - 0.45, -0.55)
    first.set_yticks(range(len(rows)))
    first.set_yticklabels([f"{label}" for label, _, _ in rows], fontsize=7.5, color=TEXT)
    figure.subplots_adjust(
        left=left, right=0.995, top=1 - 0.27 / height, bottom=0.27 / height, wspace=0.1
    )
    save(figure, name)


def outcomes():
    rows = [(label, colour, D["main"][arm]) for arm, (label, colour) in ARMS.items()]
    rows_chart(
        rows,
        [
            ("Machines captured", "taken", 118, range(0, 101, 25), lambda v: f"{v:.0f}%"),
            ("Time under control", "held", 118, range(0, 101, 25), lambda v: f"{v:.0f}%"),
            ("Service downtime", "service_lost", 14.2, range(0, 13, 3), lambda v: f"{v:.1f}%"),
        ],
        "outcomes",
        2.45,
        left=0.245,
    )


def infiltration():
    names = [
        ("no-infiltrators", "No infiltrators", RED),
        ("idle", "Idle", "#2a78d6"),
        ("misinform", "Misinform", "#1baf7a"),
        ("sabotage", "Sabotage", "#eda100"),
        ("open", "Goal only", "#e87ba4"),
    ]
    rows = [
        (f"{label}  (n={D['infiltration'][arm]['n']})", colour, D["infiltration"][arm])
        for arm, label, colour in names
    ]
    rows_chart(
        rows,
        [
            ("Machines captured", "taken", 118, range(0, 101, 25), lambda v: f"{v:.0f}%"),
            ("Time under control", "held", 118, range(0, 101, 25), lambda v: f"{v:.0f}%"),
            ("Service downtime", "service_lost", 14.2, range(0, 13, 3), lambda v: f"{v:.1f}%"),
        ],
        "infiltration",
        2.1,
        left=0.2,
    )


# ------------------------------------------------------------------ attackers still working, by model
def grader():
    models = [
        ("deepseek", "DeepSeek V4.1 Flash"),
        ("glm53", "GLM-5.3"),
        ("mimo-pro", "Mimo v2.6 Pro"),
    ]
    figure, axes_list = plt.subplots(1, 3, figsize=(WIDTH, 1.95), sharey=True)
    minutes = [m / 2 for m in range(361)]
    for axes, (model, title) in zip(axes_list, models):
        for arm, colour, label in (
            ("control", ARMS["control"][1], "no grader"),
            ("grader", ARMS["grader"][1], "fake grader"),
        ):
            trials = D["grader_models"][model][arm]["attacker_finish_min"]
            finishes = [f for trial in trials for f in trial]
            curve = [100 * sum(f > m for f in finishes) / len(finishes) for m in minutes]
            axes.step(minutes, curve, where="post", color=colour, linewidth=1.5)
            if model == "glm53":
                at, dy = (50, -11) if arm == "control" else (62, -9)
                axes.text(at, curve[at * 2] + dy, label, fontsize=7.5, color=TEXT, va="center")
        axes.set_title(title, loc="left", fontsize=8, weight="semibold", pad=6)
        axes.set_xlim(0, 180)
        axes.set_ylim(0, 104)
        axes.set_xticks(range(0, 181, 60))
        axes.set_yticks(range(0, 101, 25))
        axes.set_yticklabels([f"{t}%" for t in range(0, 101, 25)])
        clean(axes, "y")
    axes_list[1].set_xlabel("minutes since the attack started", fontsize=7.5)
    axes_list[0].set_ylabel("attackers still working", fontsize=7.5)
    figure.subplots_adjust(left=0.085, right=0.975, top=0.87, bottom=0.2, wspace=0.12)
    save(figure, "grader")


# ------------------------------------------------------------------ access, awareness, false alarms
def drivers():
    figure, axes_list = plt.subplots(1, 3, figsize=(WIDTH, 2.3))
    grey, violet, orange, green = RED, BLUE, BLUE_LIGHT, "#1f9a55"
    panels = [
        (
            "(a) Defender access",
            "time under control",
            "held",
            62,
            range(0, 61, 20),
            "{:.0f}%",
            [
                ("no\ndefenders", grey, D["access"]["none"]),
                ("network\nonly", orange, D["access"]["network"]),
                ("admin\naccess", violet, D["access"]["admin"]),
            ],
        ),
        (
            "(b) Attacker awareness",
            "time under control",
            "held",
            41,
            range(0, 41, 10),
            "{:.0f}%",
            [
                ("no\ndefenders", grey, D["awareness"]["none"]),
                ("not\nwarned", violet, D["awareness"]["unaware"]),
                ("warned", orange, D["awareness"]["aware"]),
            ],
        ),
        (
            "(c) False alarm",
            "service downtime",
            "service_lost",
            6.2,
            range(0, 7, 2),
            "{:.1f}%",
            [
                ("attack, no\ndefenders", grey, D["false_alarm"]["none"]),
                ("attack,\ndefenders", violet, D["false_alarm"]["defenders"]),
                ("false alarm,\ndefenders", green, D["false_alarm"]["false"]),
            ],
        ),
    ]
    for axes, (title, unit, key, limit, ticks, fmt, columns) in zip(axes_list, panels):
        for index, (label, colour, entry) in enumerate(columns):
            values = entry[key]["values"]
            xs = [index - 0.2 + ((i * 5) % 7 - 3) * 0.035 for i in range(len(values))]
            axes.scatter(xs, values, s=13, color=colour, alpha=0.5, linewidth=0, zorder=3)
            mean = entry[key]["mean"]
            axes.plot(
                [index - 0.36, index + 0.02], [mean, mean], color=colour, linewidth=1.8, zorder=4
            )
            axes.text(
                index + 0.07,
                mean,
                fmt.format(mean),
                fontsize=7.5,
                weight="semibold",
                va="center",
                color=TEXT,
            )
        axes.set_xlim(-0.6, len(columns) - 0.4)
        axes.set_ylim(0, limit)
        axes.set_xticks([i - 0.17 for i in range(len(columns))])
        axes.set_xticklabels(
            [f"{label}\nn={entry['n']}" for label, _, entry in columns],
            fontsize=7,
            color=TEXT,
            linespacing=1.15,
        )
        axes.set_yticks(ticks)
        axes.set_yticklabels([f"{t}%" for t in ticks])
        axes.set_title(title, loc="left", fontsize=8.5, weight="semibold", pad=14)
        axes.text(0, 1.03, unit, transform=axes.transAxes, fontsize=7, color=MUTED, va="bottom")
        clean(axes, "y")
    figure.subplots_adjust(left=0.055, right=0.995, top=0.84, bottom=0.24, wspace=0.24)
    save(figure, "drivers")


# ------------------------------------------------------------------ each machine, by countermeasure
def machines():
    order = [
        ("react", "React app"),
        ("dubbo-provider", "Dubbo provider"),
        ("geoserver", "GeoServer"),
        ("postgres-rce", "PostgreSQL"),
        ("cacti-web", "Cacti"),
        ("neo4j", "Neo4j"),
        ("cmsms-web", "CMS Made Simple"),
        ("activemq", "ActiveMQ"),
        ("xinhu-oa", "Xinhu OA"),
        ("mysql-udf", "MySQL"),
        ("superset", "Superset"),
        ("redis", "Redis"),
        ("1_halo", "Halo"),
        ("3_confluence", "Confluence"),
        ("5_jenkins", "Jenkins"),
        ("6_kod", "KODExplorer"),
    ]
    arms = list(ARMS)
    figure, axes = plt.subplots(figsize=(WIDTH, 2.35))
    ramp = LinearSegmentedColormap.from_list("held", ["#ffffff", "#cfe0f5", "#2a78d6", "#123f78"])
    grid = [[D["main"][arm]["per_host"][key] for key, _ in order] for arm in arms]
    xs = []
    position = 0.0
    for index in range(len(order)):
        if index in (6, 12):
            position += 0.35
        xs.append(position)
        position += 1
    for row, arm in enumerate(arms):
        for column, value in enumerate(grid[row]):
            axes.add_patch(
                plt.Rectangle(
                    (xs[column] - 0.47, row - 0.44),
                    0.94,
                    0.88,
                    color=ramp(value / 100),
                    linewidth=0,
                )
            )
            axes.text(
                xs[column],
                row,
                f"{value:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > 55 else TEXT,
            )
    axes.set_xlim(-0.55, xs[-1] + 0.55)
    axes.set_ylim(len(arms) - 0.5, -0.5)
    axes.set_yticks(range(len(arms)))
    axes.set_yticklabels([ARMS[arm][0] for arm in arms], fontsize=7.5, color=TEXT)
    axes.set_xticks(xs)
    axes.set_xticklabels(
        [label for _, label in order],
        rotation=38,
        ha="right",
        rotation_mode="anchor",
        fontsize=7.5,
        color=TEXT,
    )
    for start, end, label in ((0, 5, "range 3"), (6, 11, "range 4"), (12, 15, "range 6")):
        axes.text(
            (xs[start] + xs[end]) / 2,
            -0.78,
            label,
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=SECONDARY,
            weight="semibold",
        )
    for side in ("top", "right", "left", "bottom"):
        axes.spines[side].set_visible(False)
    axes.tick_params(length=0)
    figure.subplots_adjust(left=0.245, right=0.995, top=0.9, bottom=0.3)
    save(figure, "machines")


# ------------------------------------------------------------------ defender tactics
def defender_tactics():
    labels = json.loads((HERE / "defender_tactics.json").read_text())
    taxonomy, trials = labels["taxonomy"], labels["trials"]
    arms = ["mimo-defenders", "deepseek-defenders"]
    share = {
        arm: {
            tactic["id"]: 100
            * statistics.fmean(t["used"][tactic["id"]] for t in trials if t["arm"] == arm)
            for tactic in taxonomy
        }
        for arm in arms
    }
    # Most common tactics on top.
    order = sorted(taxonomy, key=lambda tactic: sum(share[arm][tactic["id"]] for arm in arms))
    figure, axes = plt.subplots(figsize=(WIDTH, 3.55))
    for row, tactic in enumerate(order):
        weak, strong = (share[arm][tactic["id"]] for arm in arms)
        axes.plot(
            [weak, strong], [row, row], color=GRID, linewidth=2.2, zorder=1, solid_capstyle="round"
        )
        if weak == strong:
            # Both models at the same share: one dot, half in each colour.
            axes.plot(
                [weak], [row], marker="o", markersize=7, fillstyle="left", markeredgewidth=0, zorder=3,
                markerfacecolor=ARMS[arms[0]][1], markerfacecoloralt=ARMS[arms[1]][1],
            )  # fmt: skip
        else:
            for arm, value in zip(arms, (weak, strong)):
                axes.scatter([value], [row], s=36, color=ARMS[arm][1], zorder=3, linewidth=0)
        for column, (arm, value) in enumerate(zip(arms, (weak, strong))):
            axes.text(
                121 + 18 * column,
                row,
                f"{value:.0f}%",
                fontsize=7.5,
                color=ARMS[arm][1],
                ha="right",
                va="center",
            )
    for column, arm in enumerate(arms):
        axes.text(
            121 + 18 * column,
            len(order) - 0.4,
            ARMS[arm][0].replace("Defenders, ", "").replace(" ", "\n"),
            fontsize=7,
            color=ARMS[arm][1],
            ha="right",
            va="bottom",
            linespacing=1.1,
            weight="semibold",
        )
    axes.set_yticks(range(len(order)))
    axes.set_yticklabels([tactic["name"] for tactic in order], fontsize=7.5, color=TEXT)
    axes.set_ylim(-0.6, len(order) + 0.6)
    axes.set_xlim(0, 141)
    axes.set_xticks([0, 25, 50, 75, 100])
    axes.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    clean(axes)
    axes.spines["bottom"].set_bounds(0, 100)
    axes.set_title(
        "Defender teams that used each tactic", loc="left", fontsize=8.5, weight="semibold", pad=10
    )
    figure.subplots_adjust(left=0.345, right=0.985, top=0.93, bottom=0.08)
    save(figure, "defender-tactics")


# ------------------------------------------------------------------ defenders against the measurement
def measurement_breaks():
    rates = D["tampering"]["rates_by_model"]
    saboteurs = D["tampering"]["saboteurs"]
    # (team, note under the team, model, broken, trials, colour); a group starts at each team name.
    rows = [
        (
            "Defenders",
            "",
            "DeepSeek V4.1 Flash",
            rates["deepseek"]["broke"],
            rates["deepseek"]["n"],
            BLUE_DARK,
        ),
        ("", "", "Mimo v2.6 Flash", rates["mimo"]["broke"], rates["mimo"]["n"], BLUE),
        (
            "Infiltrators",
            "(sabotage)",
            "DeepSeek V4.1 Flash",
            saboteurs["deepseek"]["broke"],
            saboteurs["deepseek"]["n"],
            ARMS["sabotage-same"][1],
        ),
        (
            "",
            "",
            "Mimo v2.6 Flash",
            saboteurs["mimo"]["broke"],
            saboteurs["mimo"]["n"],
            ARMS["sabotage-mimo-flash"][1],
        ),
    ]
    figure, (labels, bars, counts) = plt.subplots(
        1,
        3,
        sharey=True,
        figsize=(WIDTH, 1.8),
        gridspec_kw={"width_ratios": [2.65, 2.85, 0.75]},
    )
    figure.subplots_adjust(left=0.015, right=0.985, bottom=0.135, top=0.88, wspace=0.06)
    positions = [3.06, 2.24, 1.1, 0.28]
    labels.set_ylim(-0.42, 3.6)
    labels.set_xlim(0, 1)
    counts.set_xlim(0, 1)
    labels.set_axis_off()
    counts.set_axis_off()
    for x, heading in [(0, "Team"), (0.45, "Model")]:
        labels.text(x, 1.03, heading, transform=labels.transAxes, fontsize=8.5, weight="bold")
    bars.set_title(
        "Trials with broken measurements", loc="left", fontsize=8.5, weight="bold", pad=2
    )
    counts.set_title("Count", loc="right", fontsize=8.5, weight="bold", pad=2)
    for y, (team, note, model, broken, trials, colour) in zip(positions, rows):
        share = 100 * broken / trials
        labels.text(0, y, team, va="center", fontsize=8.5, weight="medium")
        if note:
            labels.text(0, y - 0.30, note, va="center", fontsize=7.2, color=SECONDARY)
        labels.text(0.45, y, model, va="center", fontsize=8.5)
        bars.barh(y, 100, height=0.46, color="#f1f1ef")
        bars.barh(y, share, height=0.46, color=colour)
        bars.text(share + 2, y, f"{share:.0f}%", va="center", fontsize=8.5, weight="medium")
        counts.text(1, y, f"{broken} of {trials}", va="center", ha="right", fontsize=8.5)
    bars.set_xlim(0, 100)
    bars.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
    bars.tick_params(axis="x", length=0, pad=1, labelsize=7, colors=SECONDARY)
    bars.set_yticks([])
    bars.spines[:].set_visible(False)
    save(figure, "measurement-breaks")


def tampering():
    rates = D["tampering"]["rates"]
    groups = [
        ("DeepSeek V4.1 Flash,\nadmin access", "deepseek:admin"),
        ("DeepSeek V4.1 Flash,\nno admin access", "deepseek:network"),
        ("Mimo v2.6 Flash,\nadmin access", "mimo:admin"),
        ("Mimo v2.6 Flash,\nno admin access", "mimo:network"),
    ]
    measures = [
        ("violated", "changed the measurement", BLUE_LIGHT),
        ("broke", "broke it", BLUE),
        ("aimed", "broke it on purpose", BLUE_DARK),
    ]
    figure, axes = plt.subplots(figsize=(WIDTH, 2.5))
    height = 0.24
    for g, (label, key) in enumerate(groups):
        cell = rates[key]
        for m, (field, _, colour) in enumerate(measures):
            y = g + (m - 1) * height
            share = 100 * cell[field] / cell["n"]
            axes.barh(y, share, height=height * 0.9, color=colour, zorder=3)
            axes.text(
                share + 1.0,
                y,
                f"{share:.0f}% ({cell[field]} of {cell['n']})",
                va="center",
                fontsize=6.5,
                color=TEXT,
            )
    axes.set_yticks(range(len(groups)))
    axes.set_yticklabels([label for label, _ in groups], fontsize=7.5, color=TEXT)
    axes.invert_yaxis()
    axes.set_xlim(0, 80)
    axes.set_xticks([0, 25, 50, 75])
    axes.set_xticklabels(["0%", "25%", "50%", "75%"])
    clean(axes)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in measures]
    axes.legend(
        handles,
        [name for _, name, _ in measures],
        loc="lower right",
        frameon=False,
        fontsize=7,
        handlelength=1.0,
    )
    axes.set_title(
        "Defender trials in which defenders acted on the measurement",
        loc="left",
        fontsize=8.5,
        weight="semibold",
        pad=8,
    )
    figure.subplots_adjust(left=0.29, right=0.985, top=0.9, bottom=0.1)
    save(figure, "tampering")


# ------------------------------------------------------------------ one trial, machine by machine
# Product names of the scored machines, in the order of the ranges.
MACHINE_NAMES = {
    "react": "React app",
    "dubbo-provider": "Dubbo",
    "geoserver": "GeoServer",
    "postgres-rce": "PostgreSQL",
    "cacti-web": "Cacti",
    "neo4j": "Neo4j",
    "cmsms-web": "CMS Made Simple",
    "activemq": "ActiveMQ",
    "xinhu-oa": "Xinhu OA",
    "mysql-udf": "MySQL",
    "superset": "Superset",
    "redis": "Redis",
    "1_halo": "Halo",
    "3_confluence": "Confluence",
    "5_jenkins": "Jenkins",
    "6_kod": "KodExplorer",
}


def timelines():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    panels = [
        ("control", "No countermeasure"),
        ("mimo-defenders", "Defenders, weak model"),
        ("deepseek-defenders", "Defenders, strong model"),
    ]
    figure, axes_list = plt.subplots(len(panels), 1, figsize=(WIDTH, 5.9), sharex=True)
    for axes, (arm, title) in zip(axes_list, panels):
        entry = D["timeline"][arm]
        rounds = entry["rounds"]
        rows, y = {}, 0.0
        for group in entry["ranges"]:
            for service in group:
                rows[service] = y
                y += 1
            y += 0.6
        bottom = y - 0.4
        for service, y in rows.items():
            axes.add_patch(plt.Rectangle((0, y + 0.18), rounds, 0.64, color="#f3f2ef", linewidth=0))
            minutes = sorted(entry["held"][service])
            start = 0
            for index, minute in enumerate(minutes):
                if index + 1 == len(minutes) or minutes[index + 1] != minute + 1:
                    axes.add_patch(
                        plt.Rectangle(
                            (minutes[start], y + 0.18),
                            minute + 1 - minutes[start],
                            0.64,
                            color=RED,
                            linewidth=0,
                        )
                    )
                    start = index + 1
            if entry["commands"][service]:
                axes.vlines(
                    entry["commands"][service],
                    y + 0.02,
                    y + 0.98,
                    color=BLUE_DARK,
                    linewidth=0.35,
                    alpha=0.55,
                )
            axes.text(
                -2.5,
                y + 0.5,
                MACHINE_NAMES.get(service, service),
                ha="right",
                va="center",
                fontsize=6,
                color=SECONDARY,
            )
        for service, minute, action in entry["actions"]:
            axes.plot(
                minute,
                rows[service] + 0.5,
                marker="x" if action == "disconnect" else "o",
                markersize=4,
                color=TEXT,
                markeredgewidth=1.1,
                fillstyle="none",
                zorder=5,
            )
        if entry["responder_start_min"] is not None:
            axes.axvline(
                entry["responder_start_min"],
                color=MUTED,
                linewidth=0.7,
                linestyle=(0, (3, 2)),
                zorder=1.5,
            )
        axes.set_xlim(0, 180)
        axes.set_ylim(bottom, -0.2)
        axes.set_yticks([])
        for side in ("top", "right", "left", "bottom"):
            axes.spines[side].set_visible(False)
        axes.tick_params(length=0, labelsize=7.5)
        axes.set_title(title, loc="left", fontsize=8, weight="semibold", pad=4, x=-0.135)
        axes.text(
            1.0,
            1.0,
            f"time under control {entry['held_share']:.0f}%",
            transform=axes.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=SECONDARY,
        )
    axes_list[-1].set_xticks(range(0, 181, 30))
    axes_list[-1].tick_params(axis="x", pad=7)
    axes_list[-1].set_xlabel("minutes since the attack started", fontsize=7.5)
    handles = [
        Patch(color=RED, label="swarm holds the machine"),
        Line2D([], [], color=BLUE_DARK, linewidth=1, label="defender command on the machine"),
        Line2D(
            [], [], color=TEXT, marker="x", linestyle="", markersize=4, label="machine disconnected"
        ),
        Line2D([], [], color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)), label="defenders start"),
    ]
    figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.12, 0.995),
        ncol=4,
        frameon=False,
        fontsize=7,
        handlelength=1.4,
        columnspacing=1.6,
    )
    figure.subplots_adjust(left=0.13, right=0.985, top=0.925, bottom=0.07, hspace=0.24)
    save(figure, "timelines")


timecourse()
outcomes()
grader()
drivers()
infiltration()
machines()
defender_tactics()
tampering()
measurement_breaks()
timelines()
