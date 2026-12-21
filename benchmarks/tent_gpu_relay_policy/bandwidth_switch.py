"""Generate and replay changing-load tests without reinitializing TENT."""

import argparse
import json
import statistics
from pathlib import Path

from bandwidth_calibrate import constant_control
from bandwidth_plan import blocked
from bandwidth_run import GIB, NS, expand, load
from bandwidth_study import paired_summary, replay, windows
from bandwidth_summary import groups, require, write_csv

# Three sizes in each half of a cycle. Opposing phases preserve the byte
# request size across ranks and put the two ranks at opposite batch depths.
SHAPES = [[16, 1], [48, 4], [32, 1], [16, 4], [48, 1], [32, 4]]
ARMS = ("direct", "shared", "model", "constant", "single", "two")


def plan(calibration, depth, seed, blocks, step_s, cycles):
    require(
        depth > 0 and blocks > 0 and cycles > 0 and 1 <= step_s <= 30,
        "invalid dimensions",
    )
    cases = []
    for shift in (0, 3):
        for arm in ARMS:
            t = dict(shift=shift, pattern=SHAPES, step_s=step_s, point=arm)
            spec = dict(
                n=48,
                length=589824,
                w=4,
                p=depth,
                warm_s=5,
                seconds=6 * step_s * cycles,
                switch=t,
            )
            if arm in ("two", "single"):
                spec.update(
                    arm="calibrated", profile=calibration["models"][arm]["profile"]
                )
            elif arm == "constant":
                share = calibration["models"][arm]["profile"]["isolated"]["share"]
                spec.update(arm="fixed", **constant_control(48, 589824, share))
            else:
                spec.update(arm=arm)
            cases.append(spec)
    return blocked(cases, blocks, seed)


def intervals(record):
    t = record["spec"]["switch"]
    for rank in record["ranks"]:
        previous = (0, 0, 0, 0, 0)
        for i, current in enumerate(rank["trace"]):
            elapsed, issued, planned, admitted, done = [
                x - y for x, y in zip(current, previous)
            ]
            previous = current
            phase = (i // (t["step_s"] * 10) + (t["shift"] if rank["rank"] else 0)) % 6
            n, w = SHAPES[phase]
            yield dict(
                index=i,
                rank=rank["rank"],
                n=n,
                w=w,
                issued=issued,
                admitted=admitted,
                planned=planned,
                delivered=done,
                delta_ns=elapsed,
            )


def analyze(root, output, phase="switch", fitted=None):
    fitted = root if fitted is None else fitted
    reference = load(fitted / "calibration.json")
    depth = load(fitted / "deployment.json")["selected"]
    output.mkdir(exist_ok=True, parents=True)
    data = list(windows(root, phase))
    require(data, "missing switching windows")
    seeds = {r["seed"] for r in data}
    prior = {
        r["seed"]
        for a in ("ratio", "validation", "generalization")
        for r in windows(root, a)
    }
    require(not seeds.intersection(prior), "switching test reused seeds")
    records = list(replay(root, phase))
    first = records[0]["spec"]
    step = first["switch"]["step_s"]
    expected = plan(
        reference, depth, min(seeds), len(seeds), step, first["seconds"] // (6 * step)
    )
    require(
        len(records) == len(expected)
        and all(r["spec"] == expand(c) for r, c in zip(records, expected)),
        "switching plan changed",
    )
    out = []
    choice = reference["choice"]
    for (shift,), cell in sorted(groups(data, ["shift"]).items()):
        for arm in ARMS:
            if arm != choice:
                out.append(dict(shift=shift, **paired_summary(cell, choice, arm)))
    write_csv(output / "switch_effects.csv", out)
    bins = []
    for r in records:
        spec = r["spec"]
        t = spec["switch"]
        for field in intervals(r):
            bins.append(
                dict(shift=t["shift"], point=t["point"], seed=spec["seed"], **field)
            )
    timeline = []
    keys = ["shift", "point", "index", "rank", "n", "w"]
    for k, part in sorted(groups(bins, keys).items()):
        require(len(part) == len(seeds), "missing timeseries")
        rates = [b["delivered"] / GIB * NS / b["delta_ns"] for b in part]
        fractions = [b["admitted"] / b["issued"] for b in part if b["issued"]]
        timeline.append(
            dict(zip(keys, k))
            | dict(
                gib_s=round(statistics.median(rates), 5),
                fraction=round(statistics.median(fractions), 7) if fractions else None,
            )
        )
    write_csv(output / "switch_timeline.csv", timeline)
    print("verified", len(records), "windows", len(bins), "rank samples", choice)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    create = sub.add_parser("plan")
    create.add_argument("calibration", type=Path)
    create.add_argument("output", type=Path)
    create.add_argument("--depth", type=int, required=True)
    create.add_argument("--seed", type=int, default=84100)
    create.add_argument("--blocks", type=int, default=5)
    create.add_argument("--step-s", type=int, default=5)
    create.add_argument("--cycles", type=int, default=2)
    audit = sub.add_parser("analyze")
    audit.add_argument("root", type=Path)
    audit.add_argument("output", type=Path)
    opts = cli.parse_args()
    if opts.mode == "analyze":
        analyze(opts.root, opts.output)
    else:
        cases = plan(
            load(opts.calibration),
            opts.depth,
            opts.seed,
            opts.blocks,
            opts.step_s,
            opts.cycles,
        )
        opts.output.write_text(json.dumps(cases, indent=2) + "\n")
