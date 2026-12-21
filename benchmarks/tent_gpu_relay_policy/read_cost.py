"""Test a per-READ service term at two unseen lengths without changing TENT."""

import argparse
import json
from math import floor
from pathlib import Path
from statistics import geometric_mean, mean, median

from bandwidth_calibrate import constant_control, owners
from bandwidth_config import read_profile
from bandwidth_plan import blocked
from bandwidth_run import load
from bandwidth_study import replay
from bandwidth_summary import bootstrap_ci, groups, read_records, require, write_csv
from probe_bandwidth import (
    MIB,
    WINDOWS,
    blocks,
    choose_granularity,
    plans,
    stats,
    summarize_points,
    verified,
)

TRAIN_KIB = (256, 1024)
TEST_KIB = (384, 768)
TOTAL = 18 * MIB
STEPS = 64


def adjusted(profile, kib, step):
    """Normalize the affine line at the reference length, before rounding."""
    require(
        type(step) is int and 0 <= step <= STEPS and 256 <= kib <= 1024,
        "invalid read-cost input",
    )
    scale = 1 + step / STEPS * (576 / kib - 1)
    out = read_profile(profile)
    for name in ("isolated", "pipelined"):
        line = out[name]
        line["share"] /= scale
        line["offset_bytes"] = floor(line["offset_bytes"] / scale + 0.5)
    return read_profile(out)


def interpolate(n, grid, k):
    # '1/8' on 18 owners means 2 owners, '2/8' means 4 rather than 4.5.
    require(len(grid) == 9 and 0 <= k <= n and n >= 8, "invalid interpolation")
    left = 0
    for i in range(1, 9):
        right = constant_control(n, TOTAL // n, i / 8)["k"]
        if k <= right:
            alpha = (k - left) / (right - left)
            return grid[i - 1] + alpha * (grid[i] - grid[i - 1])
        left = right
    raise ValueError("incomplete grid")


def fit(screen, profile):
    curves = {
        (s["w"], s["n"]): s["grid_gib_s"]
        for s in screen
        if s["n"] in {TOTAL // (kib * 1024) for kib in TRAIN_KIB}
    }
    results = []
    for step in range(STEPS + 1):
        losses = []
        for kib in TRAIN_KIB:
            length = kib * 1024
            n = TOTAL // length
            candidate = adjusted(profile, kib, step)
            for w in WINDOWS:
                grid = curves[w, n]
                line = candidate["isolated" if w == 1 else "pipelined"]
                k = owners(line, dict(n=n, length=length))
                losses.append(1 - interpolate(n, grid, k) / max(grid))
        results.append(
            dict(step=step, maximum_loss=max(losses), mean_loss=mean(losses))
        )
    best = min(results, key=lambda s: (s["maximum_loss"], s["mean_loss"], s["step"]))
    return dict(step=best["step"], weight=best["step"] / STEPS, candidates=results)


def make_plan(profile, depth, share, step):
    cases = []
    for kib in sorted(TRAIN_KIB + TEST_KIB):
        length = 1024 * kib
        n, rem = divmod(TOTAL, length)
        require(rem == 0, "inexact shape")
        for w in WINDOWS:
            base = dict(n=n, length=length, w=w, seconds=8, p=depth)
            cases.extend(
                [
                    dict(base, arm="direct"),
                    dict(base, arm="calibrated", profile=profile),
                    dict(
                        base,
                        arm="calibrated",
                        cost_step=step,
                        profile=adjusted(profile, kib, step),
                    ),
                    dict(base, **constant_control(n, length, share)),
                ]
            )
    return blocked(cases, 5, 82230)


def comparisons(rows):
    cells = groups(rows, ["length", "w"])
    require(len(cells) == 8, "missing length or window")
    for control in ("calibrated", "direct", "fixed"):
        held = {}
        for (length, w), cell in sorted(cells.items()):
            kib = length // 1024
            require(len(cell) == 20, "incomplete length block")
            if kib in TEST_KIB:
                for group in blocks(cell):
                    seed = group["adjusted"]["seed"]
                    held.setdefault(seed, []).append(
                        group["adjusted"]["gib_s"] / group[control]["gib_s"]
                    )
            yield dict(
                kib=kib, w=w, control=control, **stats(cell, "adjusted", control)
            )
        require(
            len(held) == 5 and all(len(v) == 4 for v in held.values()),
            "unpaired held-out shapes",
        )
        pairs = [geometric_mean(held[k]) for k in sorted(held)]
        lo, hi = bootstrap_ci(pairs)
        yield dict(
            kib=list(TEST_KIB),
            w=list(WINDOWS),
            control=control,
            gib_s=dict(
                change_pct=100 * (median(pairs) - 1),
                lo_pct=100 * (lo - 1),
                hi_pct=100 * (hi - 1),
                paired_ratios=pairs,
            ),
        )


def study(root, dest, planning):
    trained = load(root / "calibration.json")
    profile = trained["profile"]
    share = trained["models"]["constant"]["profile"]["isolated"]["share"]
    depth = load(root / ("deploy.json" if planning else "deployment.json"))["selected"]
    screen = (
        read_records(root / "granularity.jsonl.gz")
        if planning
        else replay(root, "granularity")
    )
    rows = verified(screen, plans("granularity", depth, profile))
    result = fit(choose_granularity(rows), profile)
    plan = make_plan(profile, depth, share, result["step"])
    require(
        {s["seed"] for s in plan}.isdisjoint({r["seed"] for r in rows}),
        "reused screening blocks",
    )
    print("readcost windows", len(plan), "weight", result["weight"])
    if planning:
        dest.write_text(json.dumps(plan, indent=2) + "\n")
        return
    samples = verified(replay(root, "readcost"), plan)
    for r in samples:
        if r["arm"] == "fixed":
            r["point"] = "fixed"
    dest.mkdir(exist_ok=True, parents=True)
    result["contrasts"] = list(comparisons(samples))
    write_csv(dest / "read_cost.csv", list(summarize_points("readcost", samples)))
    (dest / "read_cost.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--plan", action="store_true")
    opts = cli.parse_args()
    study(opts.root, opts.dest, opts.plan)
