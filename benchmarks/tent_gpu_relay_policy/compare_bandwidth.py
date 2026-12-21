"""Paired effects, per-rank balance and raw-port headroom of the frozen policy."""

import argparse
import json
from math import exp, log
from pathlib import Path
from statistics import mean, median

from bandwidth_study import load, windows
from bandwidth_summary import bootstrap_ci, groups, require, write_csv


def path_rates(row):
    """Estimate useful rates, given that every relay enters via port 4 or 5.

    Weight the total goodput by wire shares, assuming similar packet overhead.
    Do not clamp the residual. A negative one exposes estimation error.
    """
    goodput = row["gib_s"]
    rx = [row[f"recv_rx_mlx5_{i}"] for i in range(4, 8)]
    require(goodput > 0 and min(rx) >= 0 and sum(rx) > 0, "invalid port counters")
    near = goodput * sum(rx[2:]) / sum(rx)
    relay = goodput * row["fraction"]
    return {"N": near, "F": goodput - near - relay, "R": relay}


def check_paths(data):
    """Check against the actual per-flow counters of the pinned-path runs."""
    errors = []
    for row in data:
        names = row["path"].split("+")
        if not set(names) <= {"N", "F", "R"}:
            continue
        actual = {name: row[f"flow_{i}_gib_s"] for i, name in enumerate(names)}
        require(
            len(actual) == len(names)
            and abs(sum(actual.values()) / row["gib_s"] - 1) < 1e-8,
            "pinned flow accounting",
        )
        err = max(
            abs(rate - actual.get(key, 0)) for key, rate in path_rates(row).items()
        )
        errors.append((err, err / row["gib_s"]))
    require(errors, "no pinned flow data")
    return dict(
        windows=len(errors),
        max_abs_gib_s=max(x for x, _ in errors),
        max_abs_pct_of_goodput=100 * max(y for _, y in errors),
    )


def attribution(rows):
    """Additive paired changes. Average within-cell percentage points, not ratios of medians."""
    for key, cell in sorted(groups(rows, ["p", "n", "length", "w"]).items()):
        p, n, length, w = key
        by_seed = groups(cell, ["seed"])
        for (point,), part in sorted(groups(cell, ["point"]).items()):
            require(
                len(part) == len(by_seed) == len({r["seed"] for r in part}),
                "unpaired allocation",
            )
            rates = [path_rates(r) for r in part]
            result = dict(
                p=p,
                n=n,
                length=length,
                w=w,
                point=point,
                blocks=len(part),
                mean_gib_s=mean(r["gib_s"] for r in part),
                mean_donor_tx=mean(r["donor_tx"] for r in part),
            )
            for k in ("N", "F", "R"):
                result[f"mean_{k}_gib_s"] = mean(t[k] for t in rates)
            for name in ("direct", "shared"):
                controls = {r["seed"]: r for r in cell if r["point"] == name}
                require(len(controls) == len(by_seed), "missing paired direct control")
                bases = [controls[r["seed"]] for r in part]
                reference = [path_rates(r) for r in bases]
                result[f"vs_{name}_pct"] = 100 * mean(
                    r["gib_s"] / base["gib_s"] - 1
                    for r, base in zip(part, bases, strict=True)
                )
                for k in ("N", "F", "R"):
                    result[f"{k}_vs_{name}_pp"] = 100 * mean(
                        (t[k] - b[k]) / base["gib_s"]
                        for t, b, base in zip(rates, reference, bases, strict=True)
                    )
            yield {
                k: round(v, 8) if isinstance(v, float) else v for k, v in result.items()
            }


def comparisons(rows, frozen=None, constant=None):
    for key, cell in sorted(groups(rows, ["p", "n", "length", "w"]).items()):
        p, n, length, w = key
        controls = {a: a for a in ("direct", "shared", "model")}
        if frozen:
            controls["training_peak"] = str(frozen[p, n, w])
            controls["constant"] = str(
                min(range(n + 1), key=lambda i: abs(i - n * constant))
            )
        else:
            ids = {r["point"] for r in cell if r["arm"] == "fixed"}
            require(len(ids) == 1, "expected the single frozen constant control")
            controls["constant"] = next(iter(ids))
        for (seed,), block in sorted(groups(cell, ["seed"]).items()):
            points = {r["point"]: r for r in block}
            require(len(points) == len(block), "duplicate within paired block")
            test = points["calibrated"]
            for name, arm in controls.items():
                base = points[arm]
                yield dict(
                    p=p,
                    n=n,
                    length=length,
                    w=w,
                    seed=seed,
                    baseline=name,
                    point=arm,
                    goodput=test["gib_s"] / base["gib_s"],
                    p99=test["p99_ms"] / base["p99_ms"],
                    cpu=test["cpu_s_per_gib"] / base["cpu_s_per_gib"],
                    slower_rank=min(test["r0_gib_s"], test["r1_gib_s"])
                    / min(base["r0_gib_s"], base["r1_gib_s"]),
                )


def effects(pairs):
    """Summarize rates across shapes within a seed, then resample whole blocks."""
    for (p, base), group in sorted(groups(pairs, ["p", "baseline"]).items()):
        for scope in ("all", "drained", "sustained"):
            subset = [
                r
                for r in group
                if scope == "all" or (r["w"] == 1) == (scope == "drained")
            ]
            if not subset:
                continue
            blocks = groups(subset, ["seed"])
            shapes = {(r["n"], r["length"], r["w"]) for r in subset}
            require(
                blocks.keys() == groups(group, ["seed"]).keys()
                and all(
                    len(block) == len(shapes)
                    and {(r["n"], r["length"], r["w"]) for r in block} == shapes
                    for block in blocks.values()
                ),
                "missing shape in a paired block",
            )
            out = dict(
                p=p, baseline=base, scope=scope, shapes=len(shapes), blocks=len(blocks)
            )
            for stat in ("goodput", "p99", "cpu", "slower_rank"):
                ratios = [
                    exp(mean(log(r[stat]) for r in block)) for block in blocks.values()
                ]
                lo, hi = bootstrap_ci(ratios)
                for key, v in (("change", median(ratios)), ("lo", lo), ("hi", hi)):
                    out[stat + "_" + key + "_pct"] = round(100 * (v - 1), 6)
            yield out


def describe(rows, peaks):
    for key, cell in sorted(groups(rows, ["p", "n", "length", "w"]).items()):
        p, n, length, w = key
        chosen = str(peaks.get((p, n, w))) if length == 589824 else None
        for (arm,), batch in sorted(groups(cell, ["point"]).items()):
            if arm.isnumeric() and peaks and arm != chosen:
                continue
            item = dict(p=p, n=n, length=length, w=w, point=arm, blocks=len(batch))
            vals = []
            for row in batch:
                a, b = row["r0_gib_s"], row["r1_gib_s"]
                ports = [row[f"recv_rx_mlx5_{i}"] for i in range(4, 8)]
                vals.append(
                    dict(
                        gib_s=row["gib_s"],
                        fraction=row["fraction"],
                        r0=a,
                        r1=b,
                        slow=min(a, b),
                        balance=min(a, b) / max(a, b),
                        jain=(a + b) ** 2 / (2 * (a * a + b * b)),
                        p99_ms=row["p99_ms"],
                        cpu_s_per_gib=row["cpu_s_per_gib"],
                        rx_45=sum(ports[:2]),
                        rx_67=sum(ports[2:]),
                        rx_four_nominal_pct=100 * sum(ports) * 2**30 * 8 / (4 * 400e9),
                        rx_least_nominal_pct=100 * min(ports) * 2**30 * 8 / 400e9,
                        donor_tx=row["donor_tx"],
                    )
                )
            for name in vals[0]:
                item[name] = round(median(v[name] for v in vals), 7)
            yield item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    root = args.root
    args.dest.mkdir(exist_ok=True, parents=True)
    calibration = load(root / "calibration.json")
    share = calibration["models"]["constant"]["profile"]["isolated"]["share"]
    peaks = {(r["p"], r["n"], r["w"]): r["k"] for r in load(root / "selection.json")}
    totals = []
    details = []
    paths = []
    archives = load(root / "archives.json")
    checks = {
        phase: check_paths(windows(root, phase))
        for phase in ("paths", "scatterpaths")
        if phase in archives
    }
    if "ratio" in archives:
        paths.extend(
            dict(phase="ratio", **r) for r in attribution(list(windows(root, "ratio")))
        )
    for phase, fixed in (("validation", peaks), ("generalization", {})):
        if phase in archives:
            data = list(windows(root, phase))
            paired = list(comparisons(data, fixed, share))
            totals.extend(dict(phase=phase, **r) for r in effects(paired))
            details.extend(dict(phase=phase, **r) for r in describe(data, fixed))
            paths.extend(dict(phase=phase, **r) for r in attribution(data))
    require(totals and details, "missing evaluation stages")
    write_csv(args.dest / "aggregate.csv", totals)
    write_csv(args.dest / "balance.csv", details)
    write_csv(args.dest / "routes.csv", paths)
    (args.dest / "route_check.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    main()
