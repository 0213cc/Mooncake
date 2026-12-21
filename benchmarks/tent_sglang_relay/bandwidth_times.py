"""Reconcile full-input TTFT contrasts with the measured Store timeline.

The five intervals add to TTFT on each request. They are not independent
operations or measurements of processor busy time. 'store' is the larger
of the two sums of native calls in a complete paired Store session.
"""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from bandwidth_comparisons import checked
from bandwidth_open import effect, require
from bandwidth_share import write_csv

PARTS = ("queue", "before", "store", "gap", "after")


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-7)


def read_prefill(root):
    path = root / "prefill.csv"
    if not path.exists():
        return {}
    table = {}
    with path.open() as stream:
        for r in csv.DictReader(stream):
            if r.get("cut", "full") != "full":
                continue
            key = r["run"], r.get("spacing") or r["cohort"]
            values = {f: float(r[f + "_ms"]) for f in (*PARTS, "ttft")}
            require(
                key not in table
                and int(r["requests"]) > 0
                and close(sum(values[f] for f in PARTS), values["ttft"]),
                f"Non-additive or duplicate timeline for {key}",
            )
            table[key] = dict(requests=int(r["requests"]), **values)
    return table


def aggregate(table, run, subset):
    if (run, subset) in table:
        return table[run, subset]
    if subset != "all":
        return None
    # The two spacing studies only log disjoint subsets. The long study
    # also reports overlapping size and sensitivity cuts. Never sum those.
    keys = {s for (r, s) in table if r == run}
    if keys not in ({"P", "U"}, {"P", "B"}):
        return None
    rows = [table[run, k] for k in sorted(keys)]
    n = sum(r["requests"] for r in rows)
    values = {f: sum(r["requests"] * r[f] for r in rows) / n for f in (*PARTS, "ttft")}
    return dict(requests=n, **values)


def parts(row, order, table):
    subset, base, test = (row[k] for k in ("subset", "base", "test"))
    pairs = [
        (aggregate(table, b[base], subset), aggregate(table, b[test], subset))
        for b in order
    ]
    complete = [(a, b) for a, b in pairs if a is not None and b is not None]
    report = dict(study=row["study"], subset=subset, base=base, test=test)
    report["complete_blocks"] = len(complete)
    fields = ("ttft", *PARTS, "outside_store")
    for f in fields:
        for measure in ("base", "test", "delta", "low", "high"):
            report[f"{f}_{measure}_ms"] = None
    if len(complete) != len(order):
        return report
    n = int(row["requests_per_arm"])
    require(
        len(order) == int(row["blocks"])
        and all(r["requests"] * len(order) == n for p in pairs for r in p),
        "Incomplete or unequal blocks",
    )
    for field in fields:

        def value(r):
            if field == "outside_store":
                return r["ttft"] - r["store"]
            return r[field]

        change = effect([value(b) - value(a) for a, b in pairs])
        report[field + "_base_ms"] = mean(value(a) for a, b in pairs)
        report[field + "_test_ms"] = mean(value(b) for a, b in pairs)
        report[field + "_delta_ms"] = change["mean_ms"]
        report[field + "_low_ms"], report[field + "_high_ms"] = change["ci95_ms"]
    require(
        close(report["ttft_base_ms"], float(row["base_ttft_ms"]))
        and close(report["ttft_test_ms"], float(row["test_ttft_ms"]))
        and close(report["ttft_delta_ms"], float(row["ttft_delta_ms"]))
        and close(report["queue_delta_ms"], float(row["queue_delta_ms"]))
        and close(sum(report[f + "_delta_ms"] for f in PARTS), report["ttft_delta_ms"]),
        "Timeline disagrees with the full client comparison",
    )
    return report


def analyze(source):
    tables = {}
    with source.open() as stream:
        for r in csv.DictReader(stream):
            study = r["study"]
            require(
                Path(study).name == study and study.startswith("bandwidth-"),
                "Expected a sibling study directory",
            )
            if study not in tables:
                folder = source.parent / study
                _, order = checked(folder, None)
                tables[study] = order, read_prefill(folder)
            yield parts(r, *tables[study])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("comparisons", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    write_csv(args.dest, list(analyze(args.comparisons)))
