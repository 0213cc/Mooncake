"""Render measured TTFT and restart-level effects from bandwidth_replay.py."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

INK = "#142e42"
DIRECT = "#285b93"
SHARED = "#7a559c"
RELAY = "#007568"
GREY = "#607585"
TIERS = ("16", "32", "48", "all")
LABELS = ("16", "32", "48", "All")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bfd0dd",
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e1e9ed",
        "legend.frameon": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "tent-ttft",
    }
)


def save(fig, dest):
    fig.savefig(dest, metadata={"Date": None}, facecolor="white")
    dest.write_text(
        "\n".join(row.rstrip() for row in dest.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


def draw(summary, dest):
    data = summary["pooled"]
    blocks = summary["blocks"]
    count = blocks["relay"]["all"]["blocks"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.9))
    fig.subplots_adjust(left=0.07, right=0.982, top=0.741, bottom=0.215, wspace=0.245)
    fig.text(0.035, 0.912, "SGLang time to first token", weight="bold", fontsize=15)
    fig.text(
        0.035,
        0.835,
        f"DeepSeek-V2-Lite-Chat   /   TP = 2   /   12 req/s   /   {count} paired restarts   /   {data['direct']['requests']:,} requests per arm",
        color=GREY,
    )
    left.set_title("Mean TTFT across all requests", loc="left", pad=12)
    arms = [
        ("direct", "Direct", DIRECT),
        ("shared", "Direct + shared counters", SHARED),
        ("relay", "Relay", RELAY),
    ]
    for j, (arm, name, color) in enumerate(arms):
        xs = [i + (j - 1) * 0.26 for i in range(len(TIERS))]
        ys = [data[arm][t]["ttft_ms"]["mean"] for t in TIERS]
        left.bar(xs, ys, width=0.239, color=color, label=name, zorder=2)
    left.set_ylabel("TTFT (ms)")
    left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.263),
        ncol=3,
        fontsize=8.3,
        handlelength=1.4,
    )
    right.set_title("Change with relay · negative is faster", loc="left", pad=12)
    right.axhline(0, color=GREY, lw=1)
    for j, (label, color) in enumerate(
        [("relay", DIRECT), ("relay_vs_shared", SHARED)]
    ):
        for i, tier in enumerate(TIERS):
            row = blocks[label][tier]
            x = i + (j - 0.5) * 0.35
            values = row["changes"]["ttft_ms_mean"]["delta_ms"]
            # Identical offsets mean individual restart effects can be followed
            # from left to right at each tier without inventing more replicates.
            right.scatter(
                [x + 0.18 * ((b + 0.5) / count - 0.5) for b in range(count)],
                values,
                color=color,
                s=19,
                alpha=0.56,
                edgecolors="none",
                zorder=2,
            )
            interval = row["paired_block_bootstrap_95_ms"]
            if interval:
                right.plot([x, x], interval, color=color, lw=1.6, zorder=3)
                right.plot(
                    [x, x],
                    interval,
                    linestyle="none",
                    color=color,
                    marker="_",
                    ms=8,
                    zorder=3,
                )
            right.scatter(
                x,
                row["mean_ttft_delta_ms"],
                color=color,
                marker="D",
                s=36,
                edgecolors="white",
                lw=0.8,
                zorder=4,
            )
    right.set_ylabel("Paired mean difference (ms)")
    right.yaxis.set_major_locator(MaxNLocator(6))
    for ax in (left, right):
        ax.set_xticks(range(len(LABELS)), LABELS)
        ax.set_xlim(-0.51, 3.51)
        ax.set_xlabel("Target remote pages per rank and layer", labelpad=8)
    handles = [
        Line2D([], [], ls="none", marker="D", color=c, label=n, ms=5)
        for n, c in [("vs direct", DIRECT), ("vs shared", SHARED)]
    ]
    right.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(-0.01, -0.263),
        ncol=2,
        columnspacing=1,
        handletextpad=0.3,
        fontsize=8.3,
    )
    fig.text(
        0.98,
        0.043,
        "Dots show blocks. Bars show 95% CIs.",
        ha="right",
        color=GREY,
        fontsize=8.2,
    )
    save(fig, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    draw(json.loads((args.root / "summary.json").read_text()), args.root / "ttft.svg")
