"""Aggregate returned remote bytes over the union of both TP2 Store call intervals."""

import argparse
import csv
from heapq import merge
from pathlib import Path

from analyze import read_shards
from bandwidth_open import NS, load, require


def activity(streams, bounds):
    # Each rank issues synchronous calls from a single load thread.
    low, high = bounds
    require(0 < low < high and len(streams) == 2, "Invalid timing window")
    totals = [0, 0]
    busy = [0, 0]
    last = [low, low]

    def checked(rows, rank):
        for a, b, n, unknown in rows:
            require(
                last[rank] <= a < b <= high and n > 0 and unknown == 0,
                "Bad range interval",
            )
            totals[rank] += n
            busy[rank] += b - a
            last[rank] = b
            yield a, b

    union = 0
    end = low
    for a, b in merge(*(checked(rows, i) for i, rows in enumerate(streams))):
        union += max(0, b - max(end, a))
        end = max(b, end)
    both = sum(busy) - union
    require(
        min(totals) > 0 and 0 <= both <= min(busy) and 0 < union <= high - low,
        "Missing TP2 read",
    )
    return dict(
        rank0_bytes=totals[0],
        rank1_bytes=totals[1],
        rank0_ns=busy[0],
        rank1_ns=busy[1],
        either_ns=union,
        both_ns=both,
        elapsed_ns=high - low,
        wall_gib_s=sum(totals) / 2**30 * NS / (high - low),
        active_gib_s=sum(totals) / 2**30 * NS / union,
        active_fraction=union / (high - low),
        both_fraction_of_active=both / union,
    )


def analyze(root):
    summary = load(root / "summary.json")
    for i, block in enumerate(load(root / "order.json"), 1):
        for arm, name in block.items():
            path = root / name
            window = load(path / "window.json")
            start = window["start_ns"]
            duration = 240 if window.get("spacing") else 600
            result = activity(
                [read_shards(path, f"layers-{rank}") for rank in (0, 1)],
                (start, max(window["end_ns"], start + duration * NS)),
            )
            require(
                [result["rank0_bytes"], result["rank1_bytes"]]
                == summary["arms"][name]["rank_bytes"],
                "Byte mismatch",
            )
            yield dict(block=i, arm=arm, run=name, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = list(analyze(args.root))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
