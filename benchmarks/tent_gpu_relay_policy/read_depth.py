"""Check 256 KiB relay throughput and active concurrency in separate runs."""

import argparse
import json
from itertools import product
from pathlib import Path
from statistics import mean, median

from bandwidth_plan import blocked
from bandwidth_study import replay
from bandwidth_summary import groups, require, write_csv
from probe_bandwidth import stats, verified

K = (18, 27, 72)
DEPTHS = (1, 4, 16)


def plan():
    shape = dict(n=72, length=256 << 10, w=4, seconds=8)
    points = [dict(shape, k=k, p=p) for k, p in product(K, DEPTHS)]
    return blocked([dict(shape, arm="direct"), *points], 5, 83000) + blocked(
        [dict(item, metrics=True) for item in points], 2, 83010
    )


def describe(rows):
    for (k, p), samples in sorted(groups(rows, ["k", "p"]).items()):
        timed = [s for s in samples if not s["metrics"]]
        diag = [s for s in samples if s["metrics"]]
        require(len(timed) == 5 and len(diag) == (2 if k else 0), "incomplete cell")
        r = dict(k=k, p=p)
        for label in ("gib_s", "p99_ms", "slow", "cpu_s_per_gib"):
            r[label] = median(t[label] for t in timed)
        r["relay_reads_s"] = median(
            t["fraction"] * t["gib_s"] * (1 << 30) / t["length"] for t in timed
        )
        if diag:
            r["diagnostic_gib_s"] = mean(t["gib_s"] for t in diag)
            for label in (
                "active_mean",
                "wait_mean",
                "active_us",
                "wait_us",
                "rdma_us",
                "nvlink_us",
            ):
                r[label] = mean(t[f"r{rank}_{label}"] for t in diag for rank in (0, 1))
            r["peak"] = max(t[f"r{rank}_peak"] for t in diag for rank in (0, 1))
        yield r


def contrasts(rows):
    for k in K:
        cell = [
            dict(s, point=s["p"] if s["k"] else "direct")
            for s in rows
            if not s["metrics"] and s["k"] in (0, k)
        ]
        for p in DEPTHS:
            for ref in ("direct", 1):
                if ref != p:
                    yield dict(k=k, p=p, control=ref, **stats(cell, p, ref))


def study(root, output):
    rows = verified(replay(root, "readdepth"), plan())
    output.mkdir(exist_ok=True, parents=True)
    write_csv(output / "read_depth.csv", list(describe(rows)))
    (output / "read_depth.json").write_text(
        json.dumps(list(contrasts(rows)), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path, nargs="?")
    cli.add_argument("--plan", action="store_true")
    args = cli.parse_args()
    if args.plan and args.output is None:
        args.root.write_text(json.dumps(plan(), indent=2) + "\n")
    elif not args.plan and args.output is not None:
        study(args.root, args.output)
    else:
        cli.error("expected --plan FILE or RESULTS OUTPUT")
