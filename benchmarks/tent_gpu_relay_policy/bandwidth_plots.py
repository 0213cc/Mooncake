"""Render paper figures from verified, de-identified TENT archives."""

import argparse
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from bandwidth_study import separate_depths, windows
from bandwidth_summary import groups

INK = "#142e42"
BLUE = "#1661a6"
GREEN = "#007568"
ORANGE = "#b85116"
GREY = "#627382"
LILAC = "#765091"
RAILS = ["#16867a", "#74c2a8", "#235c9d", "#8ab5e2"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#c7d4db",
        "axes.titleweight": "bold",
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "grid.color": "#e1e9ed",
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "svg.fonttype": "none",
        "svg.hashsalt": "tent-relay",
    }
)


def save(fig, output, name):
    path = output / (name + ".svg")
    fig.savefig(path, metadata={"Date": None}, facecolor="white")
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


def subset(rows, **dims):
    return [r for r in rows if all(r[k] == v for k, v in dims.items())]


def series(ax, rows, key, field, color, label, marker="o", scale=1):
    data = sorted(groups(rows, [key]).items())
    x = [k[0] * scale for k, _ in data]
    samples = [[r[field] for r in block] for _, block in data]
    y = [median(part) for part in samples]
    ax.fill_between(
        x,
        [min(g) for g in samples],
        [max(g) for g in samples],
        alpha=0.12,
        color=color,
        linewidth=0,
    )
    ax.plot(
        x,
        y,
        color=color,
        lw=1.8,
        marker=marker,
        ms=4 if len(y) < 10 else 2.6,
        label=label,
    )
    return x, y


def depth(rows, diagnostic, output):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.55))
    fig.subplots_adjust(left=0.066, right=0.98, bottom=0.19, top=0.74, wspace=0.31)
    fig.text(
        0.035,
        0.91,
        "Does a deeper relay window improve delivered throughput?",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.035,
        0.835,
        "48 reads of 576 KiB per batch   /   4 batches per rank   /   100% relay   /   shading spans independent runs",
        color=GREY,
    )
    for ranks, color in [("0", BLUE), ("1", GREEN)]:
        series(axes[0], subset(rows, ranks=ranks), "p", "gib_s", color, "Rank " + ranks)
    axes[0].set_title("Single rank", loc="left")
    axes[0].set_ylabel("Delivered GiB/s")
    axes[0].legend(ncol=2, loc="lower right", fontsize=8)
    x, y = series(
        axes[1], subset(rows, ranks="01"), "p", "gib_s", BLUE, "TP2 aggregate"
    )
    axes[1].set_title("Both ranks", loc="left")
    axes[1].set_ylabel("Delivered GiB/s")
    for xx, yy in zip(x, y):
        axes[1].annotate(
            f"{yy:.1f}",
            (xx, yy),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            weight="bold",
            color=BLUE,
        )
    for ax in axes[:2]:
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - (hi - lo) * 0.25, hi + (hi - lo) * 0.20)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    block = subset(diagnostic, w=4)
    for r in block:
        for field in ["active", "rdma", "nvlink"]:
            r[field] = (r["r0_" + field + "_mean"] + r["r1_" + field + "_mean"]) / 2
    axes[2].set_title("Observed concurrency", loc="left")
    axes[2].set_ylabel("Mean reads per rank")
    for k, c, name in [
        ("active", INK, "Active"),
        ("rdma", GREEN, "First hop"),
        ("nvlink", ORANGE, "Second hop"),
    ]:
        series(axes[2], block, "p", k, c, name)
    axes[2].set_ylim(0, 68)
    axes[2].legend(loc="upper left", fontsize=8)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
        ax.set_xlabel("Reads per proxy thread (p)", labelpad=6)
    save(fig, output, "depth")


def workers(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.65))
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.20, top=0.74, wspace=0.24)
    fig.text(
        0.035,
        0.91,
        "Eight active slots can give very different throughput",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.035,
        0.84,
        "Both ranks   /   48 reads of 576 KiB   /   W = 4   /   all relay   /   same diagnostic build",
        color=GREY,
    )
    ax = axes[0]
    x, y = series(
        ax, subset(rows, p=1), "assigned_workers", "gib_s", BLUE, "One read per thread"
    )
    ax.set_title("One active read per thread", loc="left")
    ax.set_xticks(x)
    ax.set_xlabel("Threads assigned relay traffic per rank", labelpad=6)
    ax.set_ylabel("Delivered GiB/s")
    ax.set_ylim(0, 85)
    ax.annotate(
        f"{y[-1]:.1f}",
        (8, y[-1]),
        xytext=(0, 8),
        ha="center",
        textcoords="offset points",
        color=BLUE,
    )
    ax = axes[1]
    ax.set_title("Eight active slots per rank", loc="left")
    labels = []
    for i, a in enumerate([1, 2, 4, 8]):
        sample = subset(rows, p=8 // a, assigned_workers=a)
        g = [r["gib_s"] for r in sample]
        y = median(g)
        labels.append(f"{a} × {8//a}")
        ax.bar(i, y, width=0.59, color=GREEN if a != 8 else BLUE)
        ax.plot([i, i], [min(g), max(g)], lw=1, color=INK)
        ax.text(i, max(g) + 2, f"{y:.1f}", ha="center", weight="bold")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 85)
    ax.set_ylabel("Delivered GiB/s")
    ax.set_xlabel("Assigned threads × depth per thread", labelpad=6)
    save(fig, output, "workers")


def mixed(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.65))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.19, top=0.73, wspace=0.25)
    fig.text(
        0.035,
        0.91,
        "The value of more concurrency depends on the split",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.035,
        0.837,
        "Both ranks   /   27 MiB per rank and batch   /   shading spans five runs",
        color=GREY,
    )
    for w, ax in zip((1, 4), axes):
        ax.set_title(f"W = {w}", loc="left")
        for k, color in [(12, BLUE), (24, GREEN), (36, ORANGE)]:
            series(
                ax, subset(rows, w=w, k=k), "p", "gib_s", color, f"{k*100//48}% relay"
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
        ax.set_xlabel("Reads per proxy thread (p)", labelpad=6)
        ax.set_ylabel("Delivered GiB/s")
        ax.margins(y=0.15)
    axes[1].legend(
        loc="upper right",
        bbox_to_anchor=(1.04, 1.38),
        ncol=3,
        fontsize=8,
        handlelength=1.6,
        columnspacing=1.0,
    )
    save(fig, output, "mixed")


def paths(contiguous, scatter, output):
    names = ["N", "F", "L", "R", "N+F", "N+L", "N+R", "F+R", "D4"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.965, bottom=0.16, top=0.79, wspace=0.2)
    fig.text(
        0.04,
        0.927,
        "Changing the GPU that receives the DMA",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.04,
        0.866,
        "Both ranks   /   W = 4 per flow   /   dots show individual blocks   /   two-flow controls replenish independently",
        color=GREY,
    )
    ceiling = max(r["gib_s"] for r in contiguous + scatter if r["point"] in names)
    for i, (rows, label) in enumerate(
        [(contiguous, "1 × 18 MiB per batch"), (scatter, "48 × 576 KiB per batch")]
    ):
        ax = axes[i]
        ax.set_title(label, loc="left")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_xlabel("Aggregate GiB/s")
        for j, name in enumerate(names):
            series = subset(rows, point=name, ranks="01", w=4)
            values = [r["gib_s"] for r in series]
            value = median(values)
            color = GREEN if "R" in name else ORANGE if "L" in name else BLUE
            ax.barh(j, value, height=0.64, color=color, alpha=0.83)
            ax.scatter(
                values,
                [j] * len(values),
                color=INK,
                edgecolors="white",
                linewidths=0.5,
                s=22,
                zorder=4,
            )
            ax.text(
                max(values) + 0.02 * ceiling, j, f"{value:.1f}", va="center", fontsize=8
            )
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        ax.set_xlim(0, ceiling * 1.14)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.text(
        0.04,
        0.033,
        "N = near direct    F = far direct    L = local landing on donor only    R = two-hop relay    D4 = four-NIC direct scheduler",
        fontsize=8.5,
        color=GREY,
    )
    save(fig, output, "paths")


def ratio(rows, output):
    candidates = separate_depths(rows)
    depths = sorted({r["p"] for r in rows})
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.25))
    fig.subplots_adjust(
        left=0.071, right=0.984, top=0.81, bottom=0.105, wspace=0.18, hspace=0.37
    )
    fig.text(
        0.037,
        0.932,
        "Fixed relay share across the full integer grid",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.037,
        0.874,
        "Both ranks   /   576 KiB reads   /   same four NICs   /   shading spans screening runs",
        color=GREY,
    )
    fig.legend(
        handles=[
            *[
                Line2D([], [], color=color, label=f"p = {p}")
                for p, color in zip(depths, (BLUE, GREEN))
            ],
            Line2D([], [], color=ORANGE, ls="--", label="Direct"),
            Line2D([], [], color=GREY, ls=":", label="Direct + shared counters"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.989, 0.976),
        ncol=4,
        fontsize=8,
    )
    for j, w in enumerate([1, 4]):
        for i, n in enumerate([16, 32, 48]):
            ax = axes[j, i]
            cell = subset(rows, n=n, w=w)
            ax.set_title(f"{n*9//16} MiB   /   W = {w}", loc="left")
            for arm, color, style in [("direct", ORANGE, "--"), ("shared", GREY, ":")]:
                ax.axhline(
                    median(r["gib_s"] for r in subset(cell, arm=arm)),
                    ls=style,
                    color=color,
                    lw=1.4,
                )
            for pid, (p, color) in enumerate(zip(depths, (BLUE, GREEN))):
                k = subset(candidates, n=n, w=w, p=p)[0]["k"]
                x, y = series(
                    ax,
                    subset(cell, p=p, arm="fixed"),
                    "k",
                    "gib_s",
                    color,
                    "Fixed",
                    scale=100 / n,
                )
                ax.scatter(
                    x[k], y[k], s=38, zorder=3, color=color, edgecolors="white", lw=0.8
                )
                ax.text(
                    0.025 + 0.5 * pid,
                    0.945,
                    f"{k}/{n}  ·  {y[k]:.1f}",
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    color=color,
                    fontsize=8,
                    weight="bold",
                )
            lo = min(r["gib_s"] for r in cell)
            hi = max(r["gib_s"] for r in cell)
            dy = hi - lo
            ax.set_ylim(max(0, lo - 0.08 * dy), hi + 0.23 * dy)
            ax.set_xlim(-2, 102)
            ax.set_xticks([0, 25, 50, 75, 100])
            if j == 1:
                ax.set_xlabel("Relay share (%)", labelpad=6)
            if i == 0:
                ax.set_ylabel("Delivered GiB/s")
    save(fig, output, "ratio")


def ports(rows, selection, output, p):
    calibrated = any(row["point"] == "calibrated" for row in rows)
    labels_by_arm = ["D", "DS", "F", "M"] + (["C"] if calibrated else [])
    step = len(labels_by_arm) + 1
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.15))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.745, bottom=0.135, wspace=0.14)
    fig.text(
        0.038, 0.913, "Where the network traffic lands", fontsize=14, weight="bold"
    )
    fig.text(
        0.038,
        0.836,
        f"p = {p}   /   Median RX including protocol bytes   /   F = frozen share   /   M = original model"
        + ("   /   C = calibrated" if calibrated else ""),
        color=GREY,
    )
    for j, w in enumerate([1, 4]):
        ax = axes[j]
        labels = []
        x = []
        groups_to_draw = []
        for i, n in enumerate([16, 32, 48]):
            k = subset(selection, n=n, w=w, p=p)[0]["k"]
            arms = ["direct", "shared", str(k), "model"]
            if calibrated:
                arms.append("calibrated")
            for index, point in enumerate(arms):
                groups_to_draw.append(subset(rows, n=n, w=w, p=p, point=point))
                x.append(i * step + index)
                labels.append(labels_by_arm[index])
        bottom = [0] * len(x)
        for port, color in enumerate(RAILS):
            val = [
                median(r[f"recv_rx_mlx5_{port+4}"] for r in part)
                for part in groups_to_draw
            ]
            ax.bar(
                x, val, bottom=bottom, width=0.79, color=color, label=f"mlx5_{port+4}"
            )
            bottom = [v + b for v, b in zip(val, bottom)]
        ax.set_xticks(x, labels)
        ax.set_title(f"W = {w}", loc="left")
        ax.set_ylim(0, max(r["recv_rx"] for r in rows) * 1.18)
        for i, n in enumerate([9, 18, 27]):
            ax.text(
                i * step + (step - 2) / 2,
                ax.get_ylim()[1] * 0.92,
                f"{n} MiB",
                ha="center",
                fontsize=8,
                color=GREY,
            )
        if j == 0:
            ax.set_ylabel("Receiver port GiB/s")
        else:
            ax.legend(loc="upper right", bbox_to_anchor=(1, 1.42), ncol=4, fontsize=8)
    save(fig, output, f"ports-p{p}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    opts = cli.parse_args()
    opts.output.mkdir(exist_ok=True, parents=True)

    def read(*phases):
        return [r for p in phases for r in windows(opts.root, p)]

    depth(read("confirm", "confirm2"), read("diagnostic"), opts.output)
    workers(read("workers"), opts.output)
    mixed(read("mixed"), opts.output)
    paths(read("paths"), read("scatterpaths"), opts.output)
    scan = read("ratio")
    ratio(scan, opts.output)
    selection = separate_depths(scan)
    results = read("validation")
    for p in sorted({r["p"] for r in scan}):
        ports(results, selection, opts.output, p)


if __name__ == "__main__":
    main()
