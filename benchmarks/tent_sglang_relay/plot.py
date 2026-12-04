import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from analyze import load


def plot(directory, output):
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), layout="constrained")
    for arm, label, color in (
        ("direct", "Direct GDR", "#345e8e"),
        ("relay", "GDR + GPU relay", "#bc523c"),
    ):
        rows, _ = load(directory / arm)
        repeat = [row for row in rows if row["phase"] == "repeat"]
        for axis, metric in zip(axes, ("ttft_ms", "e2e_ms")):
            ordered = sorted(row[metric] for row in repeat)
            axis.step(
                ordered,
                [(index + 1) / len(ordered) for index in range(len(ordered))],
                where="post",
                label=label,
                color=color,
                linewidth=2,
            )
    for axis, title in zip(
        axes, ("Time to first token (ms)", "End-to-end latency (ms)")
    ):
        axis.set(xlabel=title, ylim=(0, 1.01), xlim=(0, None))
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", color="0.90", linewidth=0.6)
    axes[0].set_ylabel("Fraction of replay requests")
    axes[1].legend(loc="lower right", frameon=False)
    figure.savefig(output, dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.directory, args.output)
