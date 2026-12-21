"""Audit the independent Store repeat without pooling either set of restarts."""

import argparse
import csv
import gzip
from datetime import datetime
from pathlib import Path

from bandwidth_comparisons import checked
from bandwidth_open import NS, load, records, require, sha256
from bandwidth_ranges import analyze
from bandwidth_share import write_csv

# Storage cgroup samples are about ten seconds apart, while sessions for a
# whole run can finish in only eight. Report exact and padded counts separately.
PAD = 11 * NS


def samples(path):
    with gzip.open(path, "rt") as stream:
        for r in csv.DictReader(stream):
            t = datetime.fromisoformat(r["timestamp_utc"].replace("Z", "+00:00"))
            require(t.utcoffset() is not None, "Storage time must have a timezone")
            yield (int(t.timestamp()) * NS, int(r["cgroup_memory_bytes"]))


def headroom(points, begin, end, limit):
    window = [(t, n) for t, n in points if begin - PAD <= t <= end + PAD]
    inside = [n for t, n in window if begin <= t <= end]
    require(
        any(t <= begin for t, _ in window) and any(t >= end for t, _ in window),
        "Missing samples around the timed interval",
    )

    def free(n):
        return (limit - n) / 2**20

    return dict(
        samples=len(inside),
        min_free_mib=free(max(inside)) if inside else None,
        padded_samples=len(window),
        padded_min_free_mib=free(max(n for _, n in window)),
    )


def compare_inputs(left, right):
    for rank in (0, 1):
        for field in ("config", "probe"):
            name = f"{field}-{rank}.json"
            a, b = (load(d / name) for d in (left, right))
            if field == "probe":
                a, b = a["references"], b["references"]
            require(a == b, f"Changed {name} in {right.name}")
        name = f"rank-{rank}.jsonl.gz"
        a, b = (records(d / name) for d in (left, right))
        require(
            [r[:2] for r in a] == [r[:2] for r in b],
            f"Changed page ranges for {right.name} rank {rank}",
        )


def compare(original, repeat, storage):
    first, order = checked(original, None)
    second, next_order = checked(repeat, None)
    require(
        order == next_order
        and load(original / "source.json") == load(repeat / "source.json")
        and load(repeat / "versions.json")["replication"]["original_results"]
        == sha256(original / "summary.json")
        and max(r["end"] for r in first["arms"].values())
        < min(r["begin"] for r in second["arms"].values()),
        "Wrong source or overlapping experiments",
    )
    # Check individual records, full measurements, probes and decisions.
    for root, report in ((original, first), (repeat, second)):
        require(analyze(root) == report, f"Cannot reproduce {root}")
    with (repeat / "holder.csv").open() as f:
        limits = {int(row["limit_bytes"]) for row in csv.DictReader(f)}
    require(len(limits) == 1, "Unknown or changing memory limit")
    limit = limits.pop()
    points = list(samples(storage))
    for block, settings in enumerate(order, 1):
        for arm, run in settings.items():
            compare_inputs(original / run, repeat / run)
            for name, source in (("original", first), ("repeat", second)):
                r = source["arms"][run]
                yield dict(
                    experiment=name,
                    block=block,
                    arm=arm,
                    run=run,
                    begin_ns=r["begin"],
                    end_ns=r["end"],
                    sessions=r["sessions"],
                    single_ms=r["single_ms"],
                    wall_gib_s=r["wall_gib_s"],
                    limit_bytes=limit,
                    **headroom(points, r["begin"], r["end"], limit),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "repeat", "storage", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    write_csv(args.output, list(compare(args.original, args.repeat, args.storage)))
