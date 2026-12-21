"""Plot paired differences between later-rank layer returns and first-token delivery."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from plot_bandwidth_replay import DIRECT, GREY, RELAY, SHARED, plt, save


def draw(root):
    blocks = json.loads((root / "order.json").read_text())
    report = json.loads((root / "summary.json").read_text())
    with (root / "timeline.csv").open() as stream:
        data = list(csv.DictReader(stream))
    spacing = data[0]["spacing"] != "pulse"
    batch = any(r["spacing"] == "B" for r in data)
    long = any(r["spacing"] == "L" for r in data)
    base = "fixed" if "fixed" in blocks[0] and not (batch or long) else "direct"
    test = "ready" if "ready" in blocks[0] else "relay"
    treatment = "Relay" if test == "relay" else "Relay with RDMA ordering"
    control = "fixed 37.5%" if base == "fixed" else "direct"
    assert test + "_vs_" + base in report["deltas"]
    pairs = {(b[base], b[test]) for b in blocks}
    fig, axes = plt.subplots(1, 2, figsize=(11.9, 5.15), sharey=True)
    fig.subplots_adjust(left=0.073, right=0.97, top=0.728, bottom=0.235, wspace=0.12)
    fig.text(
        0.037, 0.91, "When do both ranks finish reading?", weight="bold", fontsize=15
    )
    fig.text(
        0.037,
        0.845,
        f"{treatment} minus {control}   /   elapsed time from forward entry   /   equal weight per restart block   /   negative means earlier",
        color=GREY,
    )
    singles = (42, 48, 60)
    panels = [
        ("pulse", 1, singles, "One request per Store session"),
        ("pulse", 2, (90, 108), "Two requests per Store session"),
    ]
    if spacing:
        panels = [
            ("U", 1, singles, "Even arrivals  ·  single-request sessions"),
            ("P", 1, singles, "Two at once  ·  single-request sessions"),
        ]
    if batch:
        panels = [
            ("P", 1, singles, "Separate calls  ·  single-request sessions"),
            ("B", 2, (90, 108), "One batch call  ·  two-request sessions"),
        ]
    if long:
        panels = [
            ("U", 1, (45, 54), "Half prefix  ·  8 requests/s"),
            ("L", 1, (90, 108), "Full prefix  ·  4 requests/s"),
        ]
    for ax, (kind, members, sizes, title) in zip(axes, panels, strict=True):
        ax.axhline(0, color=GREY, lw=0.9)
        ax.axvspan(28, 32, color="#eef3f7", lw=0)
        ax.set_title(title, loc="left", pad=10)
        for j, (n, color) in enumerate(
            zip(sizes, [DIRECT, RELAY, SHARED], strict=False)
        ):
            values = [
                r
                for r in data
                if (r["base"], r["test"]) in pairs
                and int(r["pages"]) == n
                and int(r["members"]) == members
                and r["spacing"] == kind
            ]
            if not values:
                continue

            def delta(r, field):
                return float(r["test_" + field + "_ms"]) - float(
                    r["base_" + field + "_ms"]
                )

            y = [
                mean(
                    delta(r, "entry_to_return") for r in values if int(r["layer"]) == k
                )
                for k in range(1, 28)
            ]
            rows = [r for r in values if int(r["layer"]) == 27]
            end = mean(delta(r, "entry_to_token") for r in rows)
            x = 30 + (j - (len(sizes) - 1) / 2) * 1.05
            ax.plot(range(1, 28), y, color=color, lw=2, label=f"{n} pages")
            ax.plot([27, x], [y[-1], end], color=color, ls=":", lw=1.35)
            ax.scatter(27, y[-1], s=17, color=color, zorder=3)
            ax.scatter(
                x,
                end,
                s=37,
                marker="D",
                edgecolor="white",
                lw=0.6,
                color=color,
                zorder=3,
            )
        ax.set_xlim(0.5, 32)
        ax.set_xticks(
            [1, 5, 9, 13, 17, 21, 25, 30],
            ["1", "5", "9", "13", "17", "21", "25", "Token"],
        )
        ax.set_xlabel("Layer number", labelpad=6)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(
                loc="upper left",
                bbox_to_anchor=(0, -0.192),
                ncol=len(sizes),
                fontsize=8.5,
            )
    axes[0].set_ylabel("Paired change (ms)")
    fig.text(
        0.037,
        0.027,
        "Each line tracks the later Store return across the two ranks. Diamonds show the first generated token. Only requests with equal session membership are compared.",
        color=GREY,
        fontsize=8.3,
    )
    save(fig, root / "timeline.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    draw(parser.parse_args().root)
