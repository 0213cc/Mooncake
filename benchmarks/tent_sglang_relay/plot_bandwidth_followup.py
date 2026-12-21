"""Render the reader-only test and the SGLang arrival experiments."""

import argparse
import json
from statistics import mean
from pathlib import Path

from plot_bandwidth_replay import DIRECT, GREY, INK, RELAY, SHARED, plt, save


def header(fig, title, subtitle):
    fig.text(0.032, 0.916, title, fontsize=15, weight="bold")
    fig.text(0.032, 0.845, subtitle, fontsize=9.3, color=GREY)


def interval(ax, x, effect, color):
    ax.plot([x, x], effect["ci95_ms"], lw=2.5, color=color, zorder=2)
    points = effect["deltas_ms"]
    ax.scatter(
        [x + (i - 2.5) * 0.037 for i in range(len(points))],
        points,
        facecolor="white",
        edgecolor=color,
        s=17,
        lw=0.9,
        zorder=3,
    )
    ax.scatter(x, effect["mean_ms"], color=color, s=32, marker="D", zorder=4)


def ranges(report, order, dest):
    sizes = [42, 48, 60, 90, 108]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.8, 5.35), gridspec_kw={"width_ratios": [1, 1.2]}
    )
    fig.subplots_adjust(left=0.074, right=0.972, top=0.72, bottom=0.205, wspace=0.23)
    header(
        fig,
        "Store reads on both TP ranks",
        "Two independent GPU readers   /   27 native range calls per session   /   six paired restart blocks   /   40 sessions per size and run",
    )
    for tag, label, color, marker in [
        ("direct", "Direct", DIRECT, "o"),
        ("relay", "Relay", SHARED, "s"),
        ("ready", "RDMA-ordered relay", RELAY, "D"),
    ]:
        data = [report["arms"][b[tag]] for b in order]
        values = [mean(r[str(n)]["duration_ms"]["mean"] for r in data) for n in sizes]
        left.plot(sizes, values, lw=1.8, marker=marker, ms=5, color=color, label=label)
    left.set_xticks(sizes)
    left.set_xlabel("Remote pages per rank", labelpad=8)
    left.set_ylabel("Mean session duration (ms)", labelpad=8)
    left.legend(loc="upper left", fontsize=8.1)
    left.set_title("From first start to last return", loc="left", pad=12)
    right.set_title("Second-hop change relative to relay", loc="left", pad=12)
    right.axhline(0, ls="--", color=GREY, lw=0.9)
    right.axvspan(-0.42, 0.42, color="#e9f5f2", zorder=0, lw=0)
    for i, n in enumerate(["single", *sizes]):
        delta = report["deltas"]["ready_vs_relay"][str(n)]
        interval(right, i, delta, RELAY)
    right.set_xticks(range(6), ["Weighted", *map(str, sizes)], fontsize=8.5)
    right.set_xlabel("Remote pages per rank", labelpad=8)
    right.set_ylabel("Paired change (ms)", labelpad=8)
    right.set_xlim(-0.56, 5.44)
    fig.text(
        0.037,
        0.055,
        "Weighted uses 42, 48 and 60 pages in a 1 / 2 / 1 ratio. Dots are block differences. Diamonds and bars show the mean and its 95% bootstrap interval.",
        color=GREY,
        fontsize=8.5,
    )
    save(fig, dest / "ranges.svg")


def spacing(report, order, dest):
    t = "ready" if "ready" in report["pooled"] else "relay"
    name = "RDMA-ordered relay" if t == "ready" else "Relay"
    pooled = report["pooled"]
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(12.2, 5.65), gridspec_kw={"width_ratios": [1, 1, 1.26]}
    )
    fig.subplots_adjust(left=0.069, right=0.977, top=0.727, bottom=0.224, wspace=0.27)
    header(
        fig,
        "Same mean arrival rate, different spacing",
        f"DeepSeek-V2-Lite-Chat   /   TP = 2   /   8 requests per second   /   {len(order)} paired blocks   /   5,760 requests per arm and spacing pattern",
    )
    for ax, key, title in [
        (a, "ttft_ms", "Time to first token"),
        (b, "store_ms", "Store calls on slower rank"),
    ]:
        for pos, (arm, label, color) in enumerate(
            [("direct", "Direct", DIRECT), (t, name, RELAY)]
        ):
            xs = [i + (pos - 0.5) * 0.34 for i in range(2)]
            ys = [pooled[arm][k][key]["mean"] for k in ("U", "P")]
            bars = ax.bar(xs, ys, color=color, width=0.32, label=label)
            ax.bar_label(bars, fmt="%.1f", fontsize=8.7, padding=4, color=INK)
        ax.set_title(title, loc="left", pad=12, fontsize=10.2)
        ax.set_xticks([0, 1], ["Even", "Two at once"], fontsize=8.8)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.set_ylabel("Mean (ms)")
    handles, labels = a.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.06, 0.095),
        fontsize=8.3,
        ncols=2,
    )
    c.set_title("TTFT change from direct", loc="left", pad=12, fontsize=10.2)
    c.axhline(0, ls="--", lw=0.9, color=GREY)
    for i, k in enumerate(("U", "P", "interaction")):
        interval(
            c,
            i,
            report["deltas"][t + "_vs_direct"][k],
            RELAY if k != "interaction" else SHARED,
        )
    c.set_xticks([0, 1, 2], ["Even", "Two at once", "Difference"], fontsize=8.7)
    c.set_xlim(-0.5, 2.5)
    c.set_ylabel("Paired change (ms)")
    fig.text(
        0.035,
        0.059,
        "Each HTTP request is separate. Two at once uses a 250 ms interval between pairs. Store time uses complete TP2 reads and is shared by both members of a batch.",
        color=GREY,
        fontsize=8.15,
    )
    fig.text(
        0.035,
        0.026,
        "Difference is the change for two at once minus the change for even spacing. Dots show restarts. Diamonds and bars show means and block-bootstrap 95% intervals.",
        color=GREY,
        fontsize=8.15,
    )
    save(fig, dest / "spacing.svg")


def batch(report, order, dest):
    pooled = report["pooled"]
    count = pooled["direct"]["B"]["requests"]
    arms = [
        ("direct", "Direct", DIRECT),
        ("fixed", "Fixed 37.5%", SHARED),
        ("relay", "Model", RELAY),
    ]
    fig, axes = plt.subplots(
        1, 3, figsize=(12.4, 5.7), gridspec_kw={"width_ratios": [1.26, 1, 1]}
    )
    fig.subplots_adjust(left=0.064, right=0.979, top=0.725, bottom=0.231, wspace=0.31)
    header(
        fig,
        "Same inputs and arrival times, two ways to submit a pair",
        f"DeepSeek-V2-Lite-Chat   /   TP = 2   /   4 pairs per second   /   {len(order)} restart blocks   /   {count:,} inputs per arm and submission mode",
    )
    ax = axes[0]
    for i, (arm, label, color) in enumerate(arms):
        xs = [x + (i - 1) * 0.27 for x in (0, 1)]
        values = [pooled[arm][k]["ttft_ms"]["mean"] for k in ("P", "B")]
        bars = ax.bar(xs, values, color=color, width=0.25, label=label)
        ax.bar_label(bars, fmt="%.1f", fontsize=8.1, padding=4, color=INK)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    ax.set_title("Time to first token", loc="left", pad=12, fontsize=10.2)
    ax.set_ylabel("Mean per input (ms)")
    ax.set_xticks([0, 1], ["Separate calls", "One batch call"])
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.049, 0.094),
        ncols=3,
        fontsize=8.7,
    )
    for panel, mode, title in zip(
        axes[1:], ["P", "B"], ["Separate calls", "One batch call"], strict=True
    ):
        panel.set_title(title, loc="left", pad=12, fontsize=10.2)
        panel.axhline(0, ls="--", lw=0.95, color=GREY)
        for i, (key, color) in enumerate(
            [
                ("fixed_vs_direct", SHARED),
                ("relay_vs_direct", RELAY),
                ("relay_vs_fixed", INK),
            ]
        ):
            interval(panel, i, report["deltas"][key][mode], color)
        panel.set_ylabel("Paired TTFT change (ms)")
        panel.set_xlim(-0.49, 2.49)
        panel.set_xticks([0, 1, 2], ["F − D", "C − D", "C − F"])
    limits = [panel.get_ylim() for panel in axes[1:]]
    for panel in axes[1:]:
        panel.set_ylim(min(y[0] for y in limits), max(y[1] for y in limits))
    fig.text(
        0.035,
        0.065,
        "D uses all four NICs directly. F and C relay through the same two idle GPUs, using a fixed share or the frozen transfer model. Negative values mean earlier tokens.",
        color=GREY,
        fontsize=8.1,
    )
    fig.text(
        0.035,
        0.025,
        "Dots show all six restart blocks. Diamonds and bars show averages and block-bootstrap 95% intervals. All inputs are included regardless of actual scheduling.",
        color=GREY,
        fontsize=8.1,
    )
    save(fig, dest / "batch.svg")


def long_inputs(report, order, dest):
    arms = [
        ("direct", "Direct", DIRECT),
        ("fixed", "Fixed 37.5%", SHARED),
        ("relay", "Model", RELAY),
    ]
    codes = ["H", "U", "L"]
    axis_labels = ["Half · 4/s", "Half · 8/s", "Full · 4/s"]
    fig, axes = plt.subplots(
        1, 3, figsize=(12.6, 5.75), gridspec_kw={"width_ratios": [1.29, 1.23, 1]}
    )
    fig.subplots_adjust(left=0.056, right=0.978, top=0.72, bottom=0.251, wspace=0.255)
    header(
        fig,
        "Does a single long request benefit from relaying?",
        "DeepSeek-V2-Lite-Chat   /   TP = 2   /   independent HTTP calls   /   full prefixes of 90 or 108 remote pages, half prefixes of 45 or 54 pages",
    )
    for j, (panel, title, label) in enumerate(
        zip(
            axes[:2],
            ("Time to first token", "Store read rate"),
            ("Mean per request (ms)", "Both ranks, active GiB/s"),
            strict=True,
        )
    ):
        for i, (arm, name, color) in enumerate(arms):
            xs = [x + (i - 1) * 0.276 for x in range(len(codes))]
            if j == 0:
                values = [report["pooled"][arm][k]["ttft_ms"]["mean"] for k in codes]
            else:
                values = [
                    mean(report["arms"][b[arm]]["active_gib_s"][k] for b in order)
                    for k in codes
                ]
            bars = panel.bar(xs, values, color=color, width=0.257, label=name)
            panel.bar_label(
                bars, fmt="%.1f", rotation=90, padding=3, color=INK, fontsize=8.2
            )
        panel.set_title(title, loc="left", pad=12, fontsize=10.5)
        panel.set_ylim(0, panel.get_ylim()[1] * 1.24)
        panel.set_ylabel(label)
        panel.set_xticks(range(3), axis_labels)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.045, 0.105),
        ncols=3,
        fontsize=9,
    )
    ax = axes[2]
    ax.set_title("Model minus direct", loc="left", pad=12, fontsize=10.5)
    ax.axhline(0, ls="--", color=GREY, lw=0.93)
    for i, code in enumerate(codes):
        interval(ax, i, report["deltas"]["relay_vs_direct"][code], RELAY)
    ax.set_ylabel("Paired TTFT change (ms)")
    ax.set_xticks(range(3), axis_labels)
    ax.set_xlim(-0.46, 2.46)
    fig.text(
        0.037,
        0.066,
        "Half at 8/s and full at 4/s offer 396 pages/s per rank. The read rate uses the union of Store call intervals and excludes gaps between calls.",
        fontsize=8.6,
        color=GREY,
    )
    fig.text(
        0.037,
        0.025,
        "Dots show all six restart blocks. Diamonds and bars show averages and block-bootstrap 95% intervals. Negative changes mean earlier tokens.",
        fontsize=8.6,
        color=GREY,
    )
    save(fig, dest / "long.svg")


def run(root):
    report = json.loads((root / "summary.json").read_text())
    order = json.loads((root / "order.json").read_text())
    render = ranges if "proceed" in report else spacing
    if "B" in report.get("pooled", {}).get("direct", {}):
        render = batch
    elif "L" in report.get("pooled", {}).get("direct", {}):
        render = long_inputs
    render(report, order, root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root)
