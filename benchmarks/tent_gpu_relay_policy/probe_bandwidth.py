"""Matched-size and rank-specific controls with independent confirmation blocks."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import geometric_mean, mean, median

from bandwidth_calibrate import constant_control
from bandwidth_plan import blocked
from bandwidth_run import expand, load
from bandwidth_study import replay
from bandwidth_summary import (
    bootstrap_ci,
    groups,
    read_records,
    require,
    summarize,
    write_csv,
)

MIB = 1 << 20
SHAPES = (1, 18, 32, 72)
WINDOWS = (1, 4)
PHASES = ("granularity", "grancheck", "asymmetric", "rankcheck")


def plans(phase, depth, profile, choices=None):
    cases = []
    if phase == "asymmetric":
        ks = range(0, 49, 12)
        return blocked(
            [
                dict(
                    p=depth,
                    n=48,
                    w=w,
                    ks=[a, b],
                    warm_s=5,
                    seconds=8,
                    chunks=128,
                    metrics=False,
                    sample=True,
                )
                for w, a, b in itertools.product(WINDOWS, ks, ks)
            ],
            3,
            79350,
        )
    if phase == "rankcheck":
        for item in choices:
            shape = dict(w=item["w"], p=depth, n=48, seconds=8)
            cases.extend(
                [
                    dict(shape, arm="direct"),
                    dict(shape, arm="calibrated", profile=profile),
                ]
            )
            cells = {(item["k"], item["k"])}
            for a, b in item["pairs"].values():
                midpoint = (a + b) // 2
                cells.update([(a, b), (b, a), (midpoint, midpoint)])
            cases.extend(dict(shape, ks=[a, b]) for a, b in sorted(cells))
        return blocked(cases, 5, 80440)
    require(phase in ("granularity", "grancheck"), "unknown probe")
    for w, n in itertools.product(WINDOWS, SHAPES):
        length = 18 * MIB // n
        shape = dict(n=n, length=length, p=depth, w=w, seconds=8)
        cases.extend(
            [
                dict(shape, arm="direct"),
                dict(shape, arm="shared"),
                dict(shape, arm="calibrated", profile=profile),
            ]
        )
        steps = range(9)
        if phase == "grancheck":
            item = next(t for t in choices if (t["w"], t["n"]) == (w, n))
            steps = sorted(set(item["eighths"].values()))
        for i in steps:
            control = constant_control(n, length, i / 8)
            cases.append(dict(shape, eighths=i, **control))
    return (
        blocked(cases, 3, 76110) if phase == "granularity" else blocked(cases, 5, 77210)
    )


def verified(records, expected):
    rows = []
    for i, (raw, spec) in enumerate(zip(records, expected, strict=True)):
        require(
            raw["name"] == f"{i:04d}" and raw["spec"] == expand(spec),
            "probe plan mismatch",
        )
        r = summarize(raw)
        if "eighths" in spec:
            r["point"] = spec["eighths"]
        r["slow"] = min(r["r0_gib_s"], r["r1_gib_s"])
        r["balance"] = r["slow"] / max(r["r0_gib_s"], r["r1_gib_s"])
        rows.append(r)
    return rows


def choose_granularity(rows):
    choices = []
    for w in WINDOWS:
        rates = {}
        for n in SHAPES:
            cell = [r for r in rows if (r["w"], r["n"]) == (w, n)]
            rates[n] = [
                median(r["gib_s"] for r in cell if r["point"] == i) for i in range(9)
            ]
        peaks = {n: t.index(max(t)) for n, t in rates.items()}

        def loss(step):
            gaps = [1 - t[step] / max(t) for t in rates.values()]
            return max(gaps), mean(gaps), step

        shared = min(range(9), key=loss)
        for n in SHAPES:
            choices.append(
                dict(
                    w=w,
                    n=n,
                    grid_gib_s=rates[n],
                    eighths=dict(shape=peaks[n], common=shared, default_size=peaks[32]),
                )
            )
    return choices


def pair_values(block, a, b, field):
    return geometric_mean([block[f"{a}/{b}"][field], block[f"{b}/{a}"][field]])


def blocks(rows):
    for _, part in sorted(groups(rows, ["seed"]).items()):
        block = {r["point"]: r for r in part}
        require(len(block) == len(part), "duplicate in probe block")
        yield block


def choose_ranks(rows, selection, depth):
    choices = []
    for w in WINDOWS:
        cells = list(blocks([r for r in rows if r["w"] == w]))

        def score(ab):
            a, b = ab
            return -median(pair_values(c, a, b, "gib_s") for c in cells), a + b, a

        a, b = min(itertools.combinations(range(0, 49, 12), 2), key=score)
        k = next(
            s["k"] for s in selection if (s["w"], s["p"], s["n"]) == (w, depth, 48)
        )
        pairs = {"coarse": [a, b]}
        for delta in (1, 6):
            d = min(delta, k, 48 - k)
            if d:
                pairs[f"offset{delta}"] = [k - d, k + d]
        choices.append(dict(w=w, k=k, pairs=pairs))
    return choices


def stats(cell, treatment, reference):
    out = {}
    for field in ("gib_s", "slow", "p99_ms"):
        ratios = []
        for block in blocks(cell):
            trial = (
                pair_values(block, *treatment, field)
                if isinstance(treatment, list)
                else block[treatment][field]
            )
            ratios.append(trial / block[reference][field])
        lo, hi = bootstrap_ci(ratios)
        out[field] = dict(
            change_pct=100 * (median(ratios) - 1),
            lo_pct=100 * (lo - 1),
            hi_pct=100 * (hi - 1),
            paired_ratios=ratios,
        )
    return out


def contrasts(phase, rows, choices):
    for item in choices:
        if phase == "grancheck":
            n, w = item["n"], item["w"]
            cell = [r for r in rows if (r["n"], r["w"]) == (n, w)]
            steps = item["eighths"]
            t = steps["shape"]
            for base in ("common", "default_size", "calibrated", "direct", "shared"):
                b = steps.get(base, base)
                yield dict(
                    n=n, w=w, control=base, coincident=(t == b), **stats(cell, t, b)
                )
        else:
            w = item["w"]
            cell = [r for r in rows if r["w"] == w]
            for name, ab in item["pairs"].items():
                m = sum(ab) // 2
                yield dict(
                    w=w,
                    contrast=name,
                    asymmetric=ab,
                    equal=m,
                    **stats(cell, ab, f"{m}/{m}"),
                )


def summarize_points(phase, rows):
    for key, data in groups(rows, ["w", "n", "point"]).items():
        w, n, pt = key
        if isinstance(pt, int):
            pt = f"{pt}/8"
        item = dict(phase=phase, w=w, n=n, point=pt, blocks=len(data))
        for field in (
            "gib_s",
            "p99_ms",
            "slow",
            "balance",
            "fraction",
            "r0_gib_s",
            "r1_gib_s",
            "r0_fraction",
            "r1_fraction",
            "cpu_s_per_gib",
        ):
            item[field] = median(r[field] for r in data)
        yield item


def study(root, dest, requested=None):
    profile = load(root / "calibration.json")["profile"]
    selection = load(root / "selection.json")
    depth = load(root / ("deploy.json" if requested else "deployment.json"))["selected"]
    choices = None
    results = {}
    points = []
    for phase in PHASES:
        if requested and ((phase.startswith("gran")) != (requested.startswith("gran"))):
            continue
        if not requested and phase not in load(root / "archives.json"):
            continue
        expected = plans(phase, depth, profile, choices)
        if requested == phase:
            dest.write_text(json.dumps(expected, indent=2) + "\n")
            print(phase, "windows", len(expected), "p", depth)
            for item in choices or []:
                print({k: v for k, v in item.items() if k != "grid_gib_s"})
            return
        records = (
            read_records(root / (phase + ".jsonl.gz"))
            if requested
            else replay(root, phase)
        )
        rows = verified(records, expected)
        points.extend(summarize_points(phase, rows))
        if phase == "granularity":
            choices = choose_granularity(rows)
            results[phase] = choices
        elif phase == "asymmetric":
            choices = choose_ranks(rows, selection, depth)
            results[phase] = choices
        else:
            results[phase] = list(contrasts(phase, rows, choices))
            choices = None
    require(points, "no probe archive")
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "probe_points.csv", points)
    (dest / "probes.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--plan", choices=PHASES)
    opt = cli.parse_args()
    study(opt.root, opt.output, opt.plan)
