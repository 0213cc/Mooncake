"""Render shape and rank allocation diagnostics from independently checked probes."""

import argparse
import csv
from pathlib import Path

from matplotlib.lines import Line2D

from bandwidth_plots import BLUE, GREEN, GREY, INK, LILAC, ORANGE, plt, save
from bandwidth_run import load
from probe_bandwidth import SHAPES, WINDOWS

SIZES = {1: "1 × 18 MiB", 18: "18 × 1 MiB", 32: "32 × 576 KiB", 72: "72 × 256 KiB"}


def granularity(points, selected, dest):
    """Use actual fractions, even when 1/8 is not an integer number of READs."""
    fig, grid = plt.subplots(2, 4, figsize=(12.5, 6), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.08, right=0.976, top=0.776, bottom=0.15, wspace=0.12, hspace=0.22
    )
    fig.text(
        0.036,
        0.927,
        "The same 18 MiB per rank, split into different reads",
        weight="bold",
        fontsize=15,
    )
    entries = [
        ("Fixed shares, 3 blocks", BLUE, "o", "-"),
        ("Frozen peak, 5 fresh blocks", ORANGE, "s", ""),
        ("Calibrated, 5 fresh blocks", GREEN, "D", ""),
        ("Direct, 5 fresh blocks", GREY, "", "--"),
    ]
    handles = [
        Line2D([], [], color=c, marker=m, ls=ls, markersize=5, label=t)
        for t, c, m, ls in entries
    ]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.03, 0.864), ncol=4)
    peak = {(e["w"], e["n"]): str(e["eighths"]["shape"]) + "/8" for e in selected}
    for i, w in enumerate(WINDOWS):
        for j, n in enumerate(SHAPES):
            ax = grid[i, j]
            x, y = zip(*(points["granularity", w, n, f"{k}/8"] for k in range(9)))
            ax.plot(x, y, marker="o", ms=3, lw=1.5, color=BLUE)
            ax.axhline(
                points["grancheck", w, n, "direct"][1], color=GREY, ls="--", lw=1
            )
            a, b = points["grancheck", w, n, peak[w, n]]
            ax.scatter(
                a,
                b,
                s=60,
                facecolor="none",
                edgecolor=ORANGE,
                lw=1.4,
                marker="s",
                zorder=4,
            )
            a, b = points["grancheck", w, n, "calibrated"]
            ax.scatter(a, b, s=19, color=GREEN, marker="D", zorder=5)
            if i == 0:
                ax.set_title(SIZES[n], loc="left", pad=9)
            if j == 0:
                ax.set_ylabel(f"W = {w}    /    GiB/s")
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_xlim(-4, 104)
    # With shared axes, freeze the range only once all panels have data.
    grid[0, 0].set_ylim(bottom=0)
    fig.text(0.525, 0.042, "Completed relay share (%)", ha="center")
    save(fig, dest, "granularity")


def rank_split(points, contrast, dest):
    """Typical aggregate goodput on the grid, paired confirmation to the right."""
    ks = range(0, 49, 12)
    lookup = {(item["w"], item["contrast"]): item for item in contrast}
    fig, axes = plt.subplots(
        1, 3, figsize=(12.1, 4.86), gridspec_kw={"width_ratios": [1, 1, 1.15]}
    )
    fig.subplots_adjust(top=0.735, bottom=0.175, left=0.066, right=0.975, wspace=0.46)
    fig.text(
        0.032,
        0.925,
        "How unequal relay counts affect the two ranks",
        weight="bold",
        fontsize=15,
    )
    fig.text(
        0.032,
        0.854,
        "48 × 576 KiB per rank   /   3 blocks per cell   /   5 independent blocks for the paired comparisons",
        color=GREY,
    )
    limit = max(
        points["asymmetric", w, 48, f"{a}/{b}"][1]
        for w in WINDOWS
        for a in ks
        for b in ks
    )
    for ax, w in zip(axes[:2], WINDOWS, strict=True):
        values = [[points["asymmetric", w, 48, f"{a}/{b}"][1] for b in ks] for a in ks]
        ax.grid(False)
        ax.set_title(f"W = {w}    /    total GiB/s", loc="left", pad=11)
        ax.imshow(values, origin="lower", cmap="Blues", vmin=0, vmax=limit)
        ax.set_xticks(range(5), list(ks))
        ax.set_yticks(range(5), list(ks))
        ax.set_xlabel("Rank 1 relay reads")
        ax.set_ylabel("Rank 0 relay reads")
        for a, row in enumerate(values):
            for b, v in enumerate(row):
                ax.text(
                    b,
                    a,
                    f"{v:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    color="white" if v > limit * 0.62 else INK,
                    weight="bold" if a == b else "normal",
                )
    ax = axes[2]
    ax.set_title("Unequal vs equal (%)", loc="left", pad=9)
    ax.grid(False)
    ax.axvline(0, ls=":", lw=1, color=GREY)
    labels = []
    for w in WINDOWS:
        for comparison in ("coarse", "offset1", "offset6"):
            record = lookup[w, comparison]
            a, b = record["asymmetric"]
            y = len(labels)
            labels.append(f"W{w}    {a} / {b}")
            for field, offset, color, marker, name in [
                ("gib_s", -0.14, BLUE, "o", "Total"),
                ("slow", 0.14, LILAC, "s", "Slower rank"),
            ]:
                item = record[field]
                ax.plot(
                    [item["lo_pct"], item["hi_pct"]],
                    [y + offset] * 2,
                    color=color,
                    lw=1.3,
                )
                ax.plot(
                    item["change_pct"],
                    y + offset,
                    marker=marker,
                    color=color,
                    ms=4.6,
                    label=name if not y else None,
                )
    ax.axhline(2.5, color="#dce4e9", lw=0.7)
    ax.set_ylim(len(labels) - 0.45, -0.6)
    ax.set_yticks(range(len(labels)), labels, fontsize=8.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.29), ncol=2)
    fig.text(
        0.035,
        0.027,
        "Pairs include both rank orders. Equal counts use the midpoint. Lines show paired 95% bootstrap intervals.",
        color=GREY,
        fontsize=8.3,
    )
    save(fig, dest, "rank-split")


def draw(source, dest):
    selected = load(source / "probes.json")
    with (source / "probe_points.csv").open(newline="") as f:
        points = {
            (r["phase"], int(r["w"]), int(r["n"]), r["point"]): (
                100 * float(r["fraction"]),
                float(r["gib_s"]),
            )
            for r in csv.DictReader(f)
        }
    dest.mkdir(exist_ok=True, parents=True)
    if "grancheck" in selected:
        granularity(points, selected["granularity"], dest)
    if "rankcheck" in selected:
        rank_split(points, selected["rankcheck"], dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    draw(args.source, args.dest)
