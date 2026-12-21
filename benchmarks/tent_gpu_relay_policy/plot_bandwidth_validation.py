"""Plot held-out bandwidth, tail latency and within-run changes in the split."""

import argparse
from pathlib import Path
from statistics import median

from bandwidth_plots import BLUE, GREEN, GREY, INK, ORANGE, LILAC, plt, save
from bandwidth_run import GIB, NS, load
from bandwidth_study import paired_summary, replay, windows
from bandwidth_summary import groups, require
from bandwidth_switch import intervals, SHAPES

LABELS = {
    "direct": "Direct",
    "shared": "Shared counters",
    "constant": "Constant share",
    "single": "One line",
    "two": "Two lines",
    "model": "Original model",
}


def heldout(rows, dest):
    fig, axes = plt.subplots(
        1, 3, figsize=(11.8, 6.85), gridspec_kw={"width_ratios": [1.25, 1.75, 1]}
    )
    fig.subplots_adjust(left=0.183, right=0.971, top=0.812, bottom=0.155, wspace=0.24)
    fig.text(
        0.03,
        0.934,
        "How the frozen allocation transfers to new workloads",
        weight="bold",
        fontsize=15,
    )
    fig.text(
        0.03,
        0.877,
        "Both ranks   /   paired by address seed   /   W = outstanding batches per rank",
        color=GREY,
    )
    axes[0].set_title("Delivered GiB/s", loc="left", pad=13)
    axes[1].set_title("Goodput change (%)", loc="left", pad=13)
    axes[2].set_title("P99 change (%)", loc="left", pad=13)
    cells = groups(rows, ["length", "n", "w"])
    order = sorted(
        cells,
        key=lambda k: (k[0] != 589824, k[0] != 589824 and -k[0], k[0] * k[1], k[2]),
    )
    names = []
    for i, key in enumerate(order):
        size, n, w = key
        cellspec = cells[key]
        label = f"{size//2**20} MiB" if size % 2**20 == 0 else f"{size//1024} KiB"
        names.append(f"{n} × {label}   W{w}")
        for ax in axes:
            if i % 2 == 0:
                ax.axhspan(i - 0.495, i + 0.495, color="#eff5f8", lw=0, zorder=0)
        val = next(r["point"] for r in cellspec if r["arm"] == "fixed")
        y = 0
        for ref, delta, color, marker, name in (
            ("direct", -0.19, BLUE, "o", "vs direct"),
            ("shared", 0, LILAC, "^", "vs shared counters"),
            (val, 0.19, ORANGE, "s", "vs global fixed share"),
        ):
            cell = paired_summary(cellspec, "calibrated", ref)
            y = cell["gib_s"]
            if ref == "direct":
                d = cell["baseline_gib_s"]
                axes[0].plot([d, y], [i, i], color="#99afbe", zorder=1, lw=1.4)
                axes[0].scatter(
                    d,
                    i,
                    color=BLUE,
                    marker="o",
                    s=19,
                    label="Direct" if i == 0 else None,
                )
            x = cell["gain_pct"]
            axes[1].plot(
                [cell["lo_pct"], cell["hi_pct"]],
                [i + delta, i + delta],
                color=color,
                lw=1.1,
            )
            axes[1].plot(
                x,
                i + delta,
                color=color,
                marker=marker,
                ms=4.3,
                label=name if i == 0 else None,
            )
            if ref == "direct":
                axes[2].plot([0, cell["p99_change_pct"]], [i, i], color=BLUE, lw=1.7)
                axes[2].scatter(cell["p99_change_pct"], i, color=BLUE, s=16)
        axes[0].scatter(
            y, i, color=GREEN, marker="D", s=23, label="Calibrated" if i == 0 else None
        )
    for idx, ax in enumerate(axes):
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.grid(False)
        ax.set_yticks(
            range(len(names)), names if idx == 0 else [""] * len(names), fontsize=8.35
        )
        ax.axvline(0, color=GREY, lw=0.85, ls=":" if idx else "-")
        ax.set_xlabel(
            ["Higher is better", "Higher is better", "vs direct · lower is better"][
                idx
            ],
            labelpad=7,
        )
    axes[0].set_xlim(left=0)
    handles = [ax.get_legend_handles_labels() for ax in axes[:2]]
    fig.legend(
        sum([v[0] for v in handles], []),
        sum([v[1] for v in handles], []),
        loc="lower left",
        bbox_to_anchor=(0.028, 0.016),
        ncol=5,
        fontsize=8.6,
        handlelength=1.5,
    )
    fig.text(
        0.97,
        0.043,
        "Lines show 95% paired bootstrap intervals.",
        ha="right",
        color=GREY,
        fontsize=8,
    )
    save(fig, dest, "heldout")


def collect(records):
    """Aggregate the two delivered rates per run before taking the median."""
    values = {}
    for record in records:
        split = record["spec"]["switch"]
        key = split["shift"], split["point"]
        for (idx,), pair in groups(intervals(record), ["index"]).items():
            pair = sorted(pair, key=lambda r: r["rank"])
            require([r["rank"] for r in pair] == [0, 1], "missing rank")
            rate = sum(r["delivered"] * NS / (GIB * r["delta_ns"]) for r in pair)
            values.setdefault((*key, idx), []).append(
                (
                    rate,
                    *[
                        r["admitted"] * 100 / r["issued"] if r["issued"] else None
                        for r in pair
                    ],
                )
            )
    series = {}
    for (shift, point, index), vals in sorted(values.items()):
        row = []
        for col in zip(*vals, strict=True):
            clean = [n for n in col if n is not None]
            row.append(median(clean) if clean else float("nan"))
        series.setdefault((shift, point), []).append((index / 10 + 0.05, *row))
    return series


def switching(records, choice, dest):
    fig, axes = plt.subplots(
        2, 2, figsize=(12.1, 6.7), gridspec_kw={"height_ratios": [1.12, 1]}
    )
    fig.subplots_adjust(
        left=0.086, right=0.98, bottom=0.188, top=0.775, wspace=0.15, hspace=0.31
    )
    time = collect(records)
    step = records[0]["spec"]["switch"]["step_s"]
    duration = records[0]["spec"]["seconds"]
    fig.text(
        0.035,
        0.932,
        "Response to a changing supply of reads",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.035,
        0.876,
        f"Uninterrupted runs   /   100 ms bins   /   medians over paired seeds   /   deployed model = {LABELS[choice].lower()}",
        color=GREY,
    )
    for j, shift in enumerate([0, 3]):
        high, low = axes[:, j]
        high.set_title(
            "Ranks in phase" if not shift else "Ranks at opposite queue depths",
            loc="left",
            pad=21,
        )
        for ax in (high, low):
            ax.set_xlim(0, duration)
            ax.set_xticks(range(0, duration + 1, step))
            for s, t in enumerate(range(0, duration, step)):
                n, w = SHAPES[s % len(SHAPES)]
                if w == 4:
                    ax.axvspan(t, t + step, color="#e8f3ef", zorder=0, lw=0)
                if ax is high:
                    ax.text(
                        t + step / 2,
                        1.025,
                        f"{n*9//16}/{w}",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        fontsize=7.45,
                        color=GREY,
                    )
        for pt, color in (
            ("direct", BLUE),
            ("constant", ORANGE),
            ("single", LILAC),
            ("two", GREEN),
        ):
            xs, ys, *_ = zip(*time[shift, pt], strict=True)
            high.plot(xs, ys, lw=0.95, color=color, label=LABELS[pt], alpha=0.94)
        xs, _, r0, r1 = zip(*time[shift, choice], strict=True)
        for label, data, color, style in [
            ("Rank 0", r0, INK, "-"),
            ("Rank 1", r1, ORANGE, "--"),
        ]:
            low.plot(xs, data, lw=1.05, color=color, ls=style, label=label)
        low.set_xlabel("Seconds", labelpad=6)
        if j == 0:
            high.set_ylabel("Delivered GiB/s")
            low.set_ylabel("Relay share (%)")
    for pair in axes:
        bottom = min(a.get_ylim()[0] for a in pair)
        top = max(a.get_ylim()[1] for a in pair)
        for a in pair:
            a.set_ylim(max(0, bottom), top)
    for i, ax in enumerate(axes[:, 0]):
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower left",
            bbox_to_anchor=(0.038 + 0.475 * i, 0.057),
            ncol=len(labels),
            handlelength=2,
            fontsize=8.3,
        )
    fig.text(
        0.045,
        0.035,
        "Top labels give MiB per batch and W for rank 0. Shading marks W = 4 on rank 0. Lower panels show admitted shares for the deployed model.",
        color=GREY,
        fontsize=8.3,
    )
    save(fig, dest, "switch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    heldout(list(windows(args.root, "generalization")), args.output)
    if "switch" in load(args.root / "archives.json"):
        switching(
            list(replay(args.root, "switch")),
            load(args.root / "calibration.json")["choice"],
            args.output,
        )
