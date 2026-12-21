"""Compare the order of two Store sessions and delivery of their first tokens."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from matplotlib.lines import Line2D

from plot_bandwidth_replay import DIRECT, GREY, INK, RELAY, plt, save


def aggregate(rows, label):
    selected = [r for r in rows if r["spacing"] == label]
    groups = {a: [r for r in selected if r["arm"] == a] for a in ("direct", "relay")}
    keys = (
        "early_start_ms",
        "early_end_ms",
        "late_start_ms",
        "late_end_ms",
        "early_token_ms",
        "late_token_ms",
    )
    expected = [(r["block"], r["matched_pairs"]) for r in groups["direct"]]
    if not expected or any(int(n) == 0 for _, n in expected):
        raise ValueError("Missing separate-session observations")
    values = []
    for arm, group in groups.items():
        if [(r["block"], r["matched_pairs"]) for r in group] != expected:
            raise ValueError(f"Different matches in {arm}")
        values.append({k: mean(float(r[k]) for r in group) for k in keys})
    return sum(int(n) for _, n in expected), values


def draw(root):
    with (root / "pairing.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 1, figsize=(11.65, 6.3))
    fig.subplots_adjust(left=0.145, right=0.827, top=0.777, bottom=0.182, hspace=0.66)
    fig.text(
        0.037,
        0.922,
        "When does each input receive its first token?",
        weight="bold",
        fontsize=15,
    )
    fig.text(
        0.037,
        0.863,
        "Same two inputs, each read separately on both paths    /    equal weight per restart block    /    8 inputs per second",
        color=GREY,
    )
    for ax, label, title in zip(
        axes, ("U", "P"), ("Even arrivals", "Two at once"), strict=True
    ):
        count, groups = aggregate(rows, label)
        ax.text(
            -0.158,
            1.10,
            f"{title}    ·    {count:,} matched pairs",
            transform=ax.transAxes,
            weight="bold",
            fontsize=10.5,
        )
        for x, caption in ((1.082, "Last read"), (1.194, "Token")):
            ax.text(
                x,
                1.10,
                caption,
                ha="right",
                transform=ax.transAxes,
                color=GREY,
                fontsize=8.6,
            )
        ax.grid(False)
        ax.grid(axis="x", lw=0.8)
        ax.set_xlim(-1, 212)
        ax.set_ylim(-0.6, 3.88)
        ax.set_xticks(range(0, 211, 30))
        heights = [3.3, 2.3, 1.0, 0]
        ax.set_yticks(
            heights, ["Direct    1", "Direct    2", "Relay     1", "Relay     2"]
        )
        ax.axhline(1.65, lw=0.7, color="#d7e4ea")
        for j, (v, color) in enumerate(zip(groups, (DIRECT, RELAY), strict=True)):
            for i, part in enumerate(("early", "late")):
                y = heights[2 * j + i]
                start = v[part + "_start_ms"]
                end = v[part + "_end_ms"]
                token = v[part + "_token_ms"]
                ax.barh(y, end - start, left=start, height=0.46, color=color, zorder=2)
                ax.plot([end, token], [y, y], color=color, lw=1.25, ls=(0, (2, 2)))
                ax.scatter(
                    token,
                    y,
                    marker="D",
                    color=color,
                    s=30,
                    edgecolor="white",
                    lw=0.5,
                    zorder=3,
                )
                for x, t in ((1.082, end), (1.194, token)):
                    ax.text(
                        x,
                        y,
                        f"{t:.1f}",
                        ha="right",
                        va="center",
                        transform=ax.get_yaxis_transform(),
                        color=color,
                        weight="bold",
                    )
    axes[1].set_xlabel("Time from the earlier forward entry (ms)", labelpad=5)
    fig.legend(
        handles=[
            Line2D(
                [], [], color=INK, lw=6, label="First Store call to last layer return"
            ),
            Line2D(
                [],
                [],
                color=INK,
                marker="D",
                ls="None",
                markersize=5,
                label="First token at the client",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.033, 0.049),
        ncol=2,
        fontsize=8.5,
    )
    fig.text(
        0.037,
        0.022,
        "Inputs 1 and 2 are ordered by forward entry. The bar includes gaps between calls across 27 layers and both ranks. No GPU kernel times are inferred.",
        color=GREY,
        fontsize=8.3,
    )
    save(fig, root / "pairing.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    draw(parser.parse_args().root)
