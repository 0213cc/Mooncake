"""Reproduce the paired SGLang open-loop figures from bandwidth_open.py."""

import argparse
import json
from pathlib import Path
from statistics import mean

from plot_bandwidth_replay import DIRECT, GREY, INK, RELAY, SHARED, plt, save
from bandwidth_open import WINDOWS

ARMS = [
    ("direct", "Direct", DIRECT, "o"),
    ("shared", "Direct + shared counters", SHARED, "s"),
    ("relay", "Relay", RELAY, "D"),
]


def styles(report):
    if "ready" in report["pooled"]:
        return [
            ("direct", "Direct", DIRECT, "o"),
            ("relay", "Relay", SHARED, "s"),
            ("ready", "Relay with RDMA ordering", RELAY, "D"),
        ]
    if "fixed" in report["pooled"]:
        return [
            ("fixed", "Fixed 37.5%", DIRECT, "o"),
            ("relay", "Calibrated share", RELAY, "D"),
        ]
    return ARMS


def trace(report, order, dest):
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11.75, 7.1),
        sharex=True,
        gridspec_kw={"height_ratios": [0.66, 1.65, 1.35]},
    )
    fig.subplots_adjust(left=0.096, right=0.975, bottom=0.105, top=0.827, hspace=0.25)
    fig.text(
        0.038,
        0.932,
        "Time to first token under independent arrivals",
        size=15,
        weight="bold",
    )
    fig.text(
        0.038,
        0.881,
        f"DeepSeek-V2-Lite-Chat   /   TP = 2   /   {len(order)} paired blocks   /   5,760 requests per run   /   no manual batching or cache flushes",
        color=GREY,
    )
    boundaries = [0]
    for sec, _ in WINDOWS:
        boundaries.append(boundaries[-1] + sec)
    axes[0].stairs([v for _, v in WINDOWS], boundaries, fill=True, color="#c8dce8")
    axes[0].set_yticks([0, 10, 20])
    axes[0].set_ylim(0, 26)
    axes[0].set_ylabel("Requests/s", labelpad=9)
    for i, (_, rate) in enumerate(WINDOWS):
        mid = (boundaries[i] + boundaries[i + 1]) / 2
        axes[0].text(mid, rate + 1, str(rate), ha="center", color=INK, fontsize=8.3)
        if rate > 12:
            for a in axes[1:]:
                a.axvspan(
                    boundaries[i], boundaries[i + 1], color="#ffe3c8", zorder=0, lw=0
                )
    for w, metric in enumerate(["ttft_ms", "queue_ms"], 1):
        ax = axes[w]
        for arm, label, color, _ in styles(report):
            perf = [report["arms"][b[arm]]["per_window"] for b in order]
            center = [
                mean(d[i][metric]["mean"] for d in perf) for i in range(len(WINDOWS))
            ]
            ax.stairs(
                center, boundaries, lw=1.7, color=color, label=label, baseline=None
            )
        ax.set_ylabel("Mean TTFT (ms)" if w == 1 else "Mean queue (ms)", labelpad=10)
        ax.set_ylim(bottom=0)
    axes[2].set_xlim(0, boundaries[-1])
    axes[2].set_xticks(range(0, 601, 60))
    axes[2].set_xlabel("Planned arrival time (s)", labelpad=6)
    axes[0].grid(False)
    axes[1].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        fontsize=8.4,
        ncol=3,
        facecolor="white",
        framealpha=0.94,
        frameon=True,
        edgecolor="none",
    )
    fig.text(
        0.974,
        0.019,
        "Window means include requests that finish later. Shading marks the 14, 16, 18 and 20 req/s pulses.",
        ha="right",
        color=GREY,
        size=8.2,
    )
    save(fig, dest / "arrivals.svg")


def effects(report, order, dest):
    arms = styles(report)
    fixed = "fixed" in report["pooled"]
    ready = "ready" in report["pooled"]
    treatment = "ready" if ready else "relay"
    fig, axes = plt.subplots(
        1, 2, figsize=(11.7, 6.65), gridspec_kw={"width_ratios": [1.06, 1]}
    )
    fig.subplots_adjust(left=0.14, right=0.976, top=0.764, bottom=0.184, wspace=0.195)
    fig.text(
        0.035,
        0.922,
        "Calibrated vs fixed relay share"
        if fixed
        else "Relay copy ordering and first-token latency"
        if ready
        else "First-token latency with and without relaying",
        size=15,
        weight="bold",
    )
    fig.text(
        0.035,
        0.85,
        f"Identical request schedules   /   {len(order)} paired blocks   /   {report['pooled']['relay']['all']['requests']:,} requests per arm",
        color=GREY,
    )
    keys = [
        ("all", "All requests"),
        ("42p", "42 pages"),
        ("48p", "48 pages"),
        ("60p", "60 pages"),
        ("r2", "2 req/s · cold start"),
        ("r8_initial", "8 req/s · initial"),
        ("r10", "10 req/s"),
        ("r12", "12 req/s"),
        ("r14", "14 req/s"),
        ("r16", "16 req/s"),
        ("r18", "18 req/s"),
        ("r20", "20 req/s"),
        ("r8_recovery", "8 req/s · recovery"),
        ("r10_48p", "10 req/s · 48 pages"),
        ("r12_48p", "12 req/s · 48 pages"),
    ]
    left, right = axes
    left.set_title("All arrivals in each group", loc="left", pad=11)
    right.set_title("Paired mean TTFT change", loc="left", pad=11)
    for ax in axes:
        ax.set_ylim(len(keys) - 0.5, -0.5)
        ax.set_yticks(
            range(len(keys)),
            [k[1] for k in keys] if ax is left else [""] * len(keys),
            fontsize=8.5,
        )
        for i in [0, 3, 7, 12]:
            ax.axhline(i + 0.5, color="#b0bfcb", lw=0.6)
        ax.grid(axis="y", ls=":", lw=0.7)
    right.axvline(0, color=GREY, lw=0.85, ls="--")
    for i, (arm, label, color, marker) in enumerate(arms):
        y = [j + (i - (len(arms) - 1) / 2) * 0.205 for j in range(len(keys))]
        x = [report["pooled"][arm][t]["ttft_ms"]["mean"] for t, _ in keys]
        left.scatter(x, y, color=color, marker=marker, s=21, label=label, zorder=3)
    left.set_xlabel("Mean TTFT (ms)", labelpad=10)
    right.set_xlabel(
        (
            "Calibrated minus fixed"
            if fixed
            else "RDMA-ordered relay minus control"
            if ready
            else "Relay minus control"
        )
        + " (ms)    ·    lower is better",
        labelpad=10,
    )
    controls = (
        [("fixed", "vs fixed 37.5%", DIRECT, "o", 0)]
        if fixed
        else [
            ("direct", "vs direct", DIRECT, "o", -0.14),
            ("relay", "vs relay", SHARED, "s", 0.14),
        ]
        if ready
        else [
            ("direct", "vs direct", DIRECT, "o", -0.14),
            ("shared", "vs shared counters", SHARED, "s", 0.14),
        ]
    )
    for arm, label, c, marker, offset in controls:
        for j, (key, _) in enumerate(keys):
            delta = report["deltas"][f"{treatment}_vs_{arm}"][key]
            y = j + offset
            right.plot(delta["ci95_ms"], [y, y], color=c, lw=1.6)
            right.scatter(
                delta["deltas_ms"],
                [y] * len(order),
                facecolor="white",
                edgecolor=c,
                s=12,
                alpha=0.64,
                lw=0.75,
                zorder=2,
            )
            right.scatter(
                delta["mean_ms"],
                y,
                color=c,
                marker=marker,
                s=21,
                zorder=3,
                label=label if j == 0 else None,
            )
    for ax in axes:
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(0, -0.158),
            ncol=3,
            fontsize=8.3,
            handletextpad=0.2,
            columnspacing=1.3,
        )
    fig.text(
        0.98,
        0.019,
        "Open dots show restarts. Lines show 95% bootstrap intervals over the paired blocks. Pulse windows enter the overall and page-size results.",
        ha="right",
        color=GREY,
        size=8.2,
    )
    save(fig, dest / "effects.svg")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    result = json.loads((args.root / "summary.json").read_text())
    blocks = json.loads((args.root / "order.json").read_text())
    trace(result, blocks, args.root)
    effects(result, blocks, args.root)
