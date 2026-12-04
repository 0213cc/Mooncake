import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from analyze import read_shards


def plot(directory, output):
    summary = json.loads((directory / "summary.json").read_text())
    runs, primary = summary["runs"], summary["primary"]
    figure, axes = plt.subplots(1, 3, figsize=(12.8, 3.6), layout="constrained")
    ticks = {
        "trace": "0.84\n(600 s)",
        "mid": "12\n(300 s)",
        "high": "24\n(300 s)",
        "pressure": "32\n(60 s)",
    }
    labels = [
        label
        for label in ticks
        if {"single", "dual", "relay"} <= primary.get(label, {}).keys()
    ]
    for arm, name, color, marker in (
        ("single", "Single GDR", "#30577d", "o"),
        ("dual", "Two direct rails", "#587444", "s"),
        ("relay", "Cross-instance relay", "#b44d32", "^"),
    ):
        for axis, field in zip(axes, ("ttft_ms", "queue_ms")):
            values = [
                runs[primary[label][arm]][field]["p95"] / 1000 for label in labels
            ]
            axis.scatter(
                range(len(labels)),
                values,
                label=name,
                color=color,
                marker=marker,
            )
        folder = directory / arm / "high"
        start = json.loads((folder / "evidence.json").read_text())["window"]["start_ns"]
        samples = list(read_shards(folder, "monitor"))
        axes[2].plot(
            [(sample["ns"] - start) / 1e9 for sample in samples],
            [sample["servers"]["B"]["num_queue_reqs"] for sample in samples],
            color=color,
            label=name,
            linewidth=1.4,
        )
    for axis, ylabel in zip(
        axes, ("P95 time to first token (s)", "P95 scheduler queue time (s)")
    ):
        axis.set(
            xlabel="Offered req/s (arrival window)",
            ylabel=ylabel,
            xticks=range(len(labels)),
            xticklabels=[ticks[label] for label in labels],
            yscale="log",
        )
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", color="0.90", linewidth=0.7)
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].axvline(300, color="0.4", ls="--", lw=1)
    axes[2].set(
        xlabel="Seconds from first arrival",
        ylabel="B waiting requests at 24 req/s",
        ylim=(0, None),
    )
    axes[2].spines[["right", "top"]].set_visible(False)
    figure.savefig(output, dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.directory, args.output)
