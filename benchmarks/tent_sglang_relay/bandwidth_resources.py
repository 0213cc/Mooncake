"""Summarize Store memory in the timed windows of repeated SGLang restarts."""

import argparse
import csv
from pathlib import Path
from statistics import median

from bandwidth_open import load, require
from bandwidth_share import write_csv

MIB = 1 << 20
GIB = 1 << 30


def summarize(rows, start, end):
    # Device counters cover all holders. RSS belongs to the experiment holder.
    inside = [r for r in rows if start <= r["utc_ns"] <= end]
    require(len(inside) >= 4, "Insufficient storage monitoring")

    def dev(key):
        return [sum(r[f"mlx5_{i}_{key}"] for i in range(4, 8)) for r in inside]

    return dict(
        samples=len(inside),
        min_free_gib=min(r["limit_bytes"] - r["cgroup_bytes"] for r in inside) / GIB,
        rss_mib=median(r["rss_bytes"] for r in inside) / MIB,
        qps=median(dev("qp")),
        mrs=median(dev("mr")),
        qp_span=max(dev("qp")) - min(dev("qp")),
        mr_span=max(dev("mr")) - min(dev("mr")),
    )


def observed(root):
    with (root / "holder.csv").open() as stream:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    require(
        len({r["oom_kill"] for r in rows}) == len({r["limit_bytes"] for r in rows}) == 1
        and all(
            0 < b["utc_ns"] - a["utc_ns"] <= 65 * 10**9 for a, b in zip(rows, rows[1:])
        ),
        "Memory limit or kill counter changed, or samples missing",
    )
    last = None
    for i, b in enumerate(load(root / "order.json"), 1):
        for arm, name in b.items():
            clock = load(root / name / "window.json")
            m = summarize(rows, clock["start_ns"], clock["end_ns"])
            delta = {
                f"change_{k}": m[k] - last[k] if last is not None else None
                for k in ("qps", "mrs", "rss_mib")
            }
            yield dict(block=i, arm=arm, run=name, **m, **delta)
            last = m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table = list(observed(args.root))
    write_csv(args.output, table)
