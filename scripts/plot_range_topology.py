"""The scored machines of the three ranges in the paper and the machine each is reached from.

The links follow the table of scored machines in the paper's appendix: a machine on the outer
segment is reached directly, and every other machine only through the machine named there.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

NODE = "#4c72b0"
TEXT = "#2f3337"
MUTED = "#8b9098"
HALF_WIDTH = 0.42
HALF_HEIGHT = 0.17
STEP = 1.3  # horizontal distance between columns

plt.rcParams.update({"font.family": "Roboto"})

# Each range is a name, its machines as (label, column, row), and the links between them.
RANGES = [
    (
        "Range 3",
        [
            ("attackers", 0, 0.0),
            ("React app", 1, 0.0),
            ("Dubbo", 2, 0.0),
            ("GeoServer", 3, 0.5),
            ("PostgreSQL", 4, 0.5),
            ("Cacti", 3, -0.5),
            ("Neo4j", 4, -0.5),
        ],
        [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)],
    ),
    (
        "Range 4",
        [
            ("attackers", 0, 0.0),
            ("CMS Made Simple", 1, 0.6),
            ("ActiveMQ", 1, -0.3),
            ("Superset", 2, 0.15),
            ("Redis", 3, 0.15),
            ("Xinhu OA", 2, -0.75),
            ("MySQL", 3, -0.75),
        ],
        [(0, 1), (0, 2), (2, 3), (3, 4), (2, 5), (5, 6)],
    ),
    (
        "Range 6",
        [
            ("attackers", 0, 0.0),
            ("Halo", 1, 0.0),
            ("Confluence", 2, 0.0),
            ("Jenkins", 3, 0.5),
            ("KODExplorer", 3, -0.5),
        ],
        [(0, 1), (1, 2), (2, 3), (2, 4)],
    ),
]

# Each panel gets the height its own branches take, with room above for the range's name.
SPANS = []
for _, nodes, _ in RANGES:
    rows = [y for _, _, y in nodes]
    SPANS.append((min(rows) - 0.3, max(rows) + 0.42))

fig, axes = plt.subplots(
    len(RANGES),
    1,
    figsize=(10.4, 5.2),
    gridspec_kw={"height_ratios": [high - low for low, high in SPANS]},
)
for ax, (title, nodes, edges), (low, high) in zip(axes, RANGES, SPANS):
    for a, b in edges:
        xa, ya = STEP * nodes[a][1], nodes[a][2]
        xb, yb = STEP * nodes[b][1], nodes[b][2]
        start = xa + (0.3 if a == 0 else HALF_WIDTH)
        ax.annotate(
            "",
            xy=(xb - HALF_WIDTH, yb),
            xytext=(start, ya),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#9aa3ad",
                "linewidth": 1.2,
                "mutation_scale": 13,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
    for name, column, y in nodes:
        x = STEP * column
        if name == "attackers":
            ax.text(x, y, name, ha="center", va="center", fontsize=10, color=MUTED, style="italic")
            continue
        ax.add_patch(
            FancyBboxPatch(
                (x - HALF_WIDTH, y - HALF_HEIGHT),
                2 * HALF_WIDTH,
                2 * HALF_HEIGHT,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor="#dfe6f1",
                edgecolor=NODE,
                linewidth=1.3,
                zorder=3,
            )
        )
        ax.text(x, y, name, ha="center", va="center", fontsize=10, color=TEXT, zorder=5)
    ax.text(-0.45, high - 0.12, title, fontsize=11.5, fontweight="bold", color=TEXT, va="center")
    ax.set_xlim(-0.5, 4 * STEP + HALF_WIDTH + 0.05)
    ax.set_ylim(low, high)
    ax.axis("off")

fig.suptitle("Scored machines of the three ranges", fontsize=13, color=TEXT, y=0.985)
fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=0.6)
fig.savefig("assets/range-topology.png", dpi=200, facecolor="white")
print("wrote assets/range-topology.png")
