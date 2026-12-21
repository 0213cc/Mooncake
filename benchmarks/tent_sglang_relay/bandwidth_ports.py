"""Bound physical traffic separately for each constant-rate SGLang window.

Each collection takes time. A monotone counter at a boundary is bracketed by
the last sample finished before it and the first one started afterwards. Bounds
below describe sampling-time uncertainty, not a confidence interval.
"""

import argparse
from collections import Counter
from pathlib import Path

from bandwidth_comparisons import checked
from bandwidth_open import NIC, NS, load, records, require
from bandwidth_share import write_csv

SECONDS = 60
RAILS = (*NIC, "donor0", "donor1")


def counts(sample):
    require(
        set(sample["nic"]) == set(NIC) and len(sample["donor_tx"]) == 2, "Missing links"
    )
    return tuple(sample["nic"][dev]["PortRcvData"] for dev in NIC) + tuple(
        sample["donor_tx"]
    )


def subtract(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def bounds(samples, start, shape):
    require(shape and all(r["ns"] <= r["end_ns"] for r in samples), "Bad timestamps")
    values = list(map(counts, samples))
    for i, (a, b) in enumerate(zip(samples, samples[1:])):
        require(
            a["end_ns"] <= b["ns"] and min(subtract(values[i + 1], values[i])) >= 0,
            "Overlapping samples or counter rollback",
        )
    sides = []
    for i in range(len(shape) + 1):
        boundary = start + i * SECONDS * NS
        left = max(
            (j for j, r in enumerate(samples) if r["end_ns"] <= boundary), default=-1
        )
        right = next((j for j, r in enumerate(samples) if r["ns"] >= boundary), None)
        require(left >= 0 and right is not None, "Unbracketed boundary")
        sides.append((left, right))
    for i, code in enumerate(shape):
        a, b = sides[i]
        c, d = sides[i + 1]
        require(b < c, "Too few samples inside window")
        lower = subtract(values[c], values[b])
        upper = subtract(values[d], values[a])
        row = dict(
            window=i,
            spacing=code,
            inside_samples=c - b + 1,
            start_gap_ms=(samples[b]["end_ns"] - samples[a]["ns"]) / 1e6,
            end_gap_ms=(samples[d]["end_ns"] - samples[c]["ns"]) / 1e6,
        )
        for dev, lo, hi in zip(RAILS, lower, upper, strict=True):
            row[dev + "_low_bytes"] = lo
            row[dev + "_high_bytes"] = hi
        yield row


def analyze(root):
    report, blocks = checked(root, None)
    for index, block in enumerate(blocks, 1):
        for arm, name in block.items():
            run = report["arms"][name]
            path = root / name
            clock = load(path / "window.json")
            shape = clock["spacing"]
            require(
                Counter(shape) in (Counter("PPUU"), Counter("PPBB"), Counter("LLHHUU")),
                "Expected repeated 60 s windows",
            )
            data = records(path / "monitor.jsonl.gz")
            hw = run["hardware"]
            expected = tuple(hw["nic"][dev]["rx_bytes"] for dev in NIC) + tuple(
                hw["donor_tx_bytes"]
            )
            require(
                subtract(counts(data[-1]), counts(data[0])) == expected,
                "Counter span disagrees with summary",
            )
            for row in bounds(data, clock["start_ns"], shape):
                yield dict(study=root.name, block=index, arm=arm, run=name, **row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("studies", nargs="+", type=Path)
    args = cli.parse_args()
    write_csv(args.output, [r for root in args.studies for r in analyze(root)])
