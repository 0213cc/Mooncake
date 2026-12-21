"""Separate admission spacing, joint admissions and pre-admission delays in each window."""

import argparse
import csv
from itertools import pairwise
from pathlib import Path
from statistics import mean

from analyze import read_shards
from bandwidth_open import WINDOWS, audit_schedule, load, require


def analyze_window(rows, rate):
    """Use request order, including zero inter-entry times for joint admissions."""
    first, last = rows[0], rows[-1]
    n = len(rows) - 1
    require(n > 0, "Too few arrivals")
    steps = [
        1000 * (b["forward_entry_s"] - a["forward_entry_s"]) for a, b in pairwise(rows)
    ]
    nonzero = [d for d in steps if d > 0]
    planned = (last["offset_ns"] - first["offset_ns"]) / 1e6
    sent = (last["send_ns"] - first["send_ns"]) / 1e6
    admitted = sum(steps)
    growth = last["queue_ms"] - first["queue_ms"]
    require(
        nonzero and abs(planned - 1000 * n / rate) < 0.00001,
        "Unexpected arrival spacing",
    )
    return dict(
        requests=len(rows),
        mean_queue_ms=mean(r["queue_ms"] for r in rows),
        mean_ttft_ms=mean(r["ttft_ms"] for r in rows),
        joint_steps=steps.count(0),
        reordered_steps=sum(d < 0 for d in steps),
        distinct_ms=mean(nonzero),
        per_request_ms=admitted / n,
        mean_planned_ms=planned / n,
        start_queue_ms=first["queue_ms"],
        end_queue_ms=last["queue_ms"],
        growth_ms=growth,
        admitted_minus_planned_ms=admitted - planned,
        sent_minus_planned_ms=sent - planned,
        entry_residual_ms=admitted - sent - growth,
    )


def analyze(root):
    cases = load(root / "snapshot/prompts.json")
    for block in load(root / "order.json"):
        for arm, name in block.items():
            rows = audit_schedule(list(read_shards(root / name, "requests")), cases)
            first = 0
            for window, (duration, rate) in enumerate(WINDOWS):
                end = first + duration * rate
                yield dict(
                    run=name,
                    arm=arm,
                    window=window,
                    rate=rate,
                    seconds=duration,
                    **analyze_window(rows[first:end], rate),
                )
                first = end


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    data = list(analyze(options.root))
    with options.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
