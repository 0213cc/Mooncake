"""Select a frozen TENT fixed-ratio candidate and validate archived reader windows."""

import argparse
import gzip
import hashlib
import json
import math
import statistics as stats
from pathlib import Path

from bandwidth_config import read_profile
from bandwidth_plan import blocked, fixed_cases
from bandwidth_run import expand, load
from bandwidth_summary import (
    groups,
    paired,
    read_records,
    require,
    summarize,
    write_csv,
)

# Splitting at window boundaries keeps each raw artifact reviewable.
MAX_PART_BYTES = 900 << 10


def median(rows, key):
    return stats.median(r[key] for r in rows)


def medians(rows, field):
    return {k: median(g, field) for (k,), g in groups(rows, ["point"]).items()}


def fingerprint(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def archive(source, output, phases):
    """Revalidate the exact run order, retain redacted counters and split by size."""
    dest = output / "raw"
    dest.mkdir(exist_ok=True, parents=True)
    manifest = {}
    for phase in phases:
        plan = load(source / f"{phase}.json")
        records = list(read_records(source / f"{phase}.jsonl.gz"))
        require(len(plan) == len(records) > 0, f"incomplete {phase}")
        for i, (raw, r) in enumerate(zip(plan, records)):
            require(
                r["name"] == f"{i:04d}" and r["spec"] == expand(raw),
                f"plan mismatch {phase} {i}",
            )
            summarize(r)
            require(
                set(r) == {"name", "gib_s", "spec", "seconds", "ranks", "telemetry"},
                "unexpected archive field",
            )
            for sample in r["telemetry"]:
                require(
                    "pids" not in sample
                    and sample.get("processes", 0) <= len(r["ranks"]),
                    "unredacted or foreign PID",
                )
        lines = [
            (
                json.dumps(r, separators=(",", ":"), sort_keys=True, allow_nan=False)
                + "\n"
            ).encode()
            for r in records
        ]

        def split(chunk):
            data = gzip.compress(b"".join(chunk), compresslevel=6, mtime=0)
            if len(data) <= MAX_PART_BYTES:
                yield data
            else:
                require(len(chunk) > 1, "single record too large")
                yield from split(chunk[: len(chunk) // 2])
                yield from split(chunk[len(chunk) // 2 :])

        parts = {}
        for i, data in enumerate(split(lines)):
            name = f"{phase}-{i:02d}.jsonl.gz"
            (dest / name).write_bytes(data)
            parts[name] = fingerprint(dest / name)
        manifest[phase] = dict(windows=len(records), parts=parts)
    (output / "archives.json").write_text(json.dumps(manifest, indent=2) + "\n")


def replay(root, phase):
    entry = load(root / "archives.json")[phase]
    count = 0
    for name, sha in sorted(entry["parts"].items()):
        path = root / "raw" / name
        require(fingerprint(path) == sha, "checksum " + name)
        for r in read_records(path):
            require(r["name"] == f"{count:04d}", "out of order " + name)
            yield r
            count += 1
    require(count == entry["windows"], "incomplete " + phase)


def windows(root, phase):
    for r in replay(root, phase):
        yield dict(phase=phase, **summarize(r))


def choose_depth(mixed, wide):
    """Compare the two blocks after normalizing to each one's p=1 control."""
    ratios = {}
    for rows, candidates in [(mixed, (4, 8)), (wide, (12, 16))]:
        cells = groups(rows, ["w", "k"])
        require(
            set(cells) == {(w, k) for w in (1, 4) for k in (12, 24, 36)},
            "missing anchor",
        )
        for key, cell in cells.items():
            point = ratios.setdefault(key, {1: 1.0})
            for p in candidates:
                info = paired(cell, 1, p)
                require(info["blocks"] >= 5, "insufficient mixed blocks")
                point[p] = info["ratio"]
    scores = {}
    for p in (4, 8, 12, 16):
        costs = [1 - pt[p] / max(pt.values()) for pt in ratios.values()]
        scores[p] = max(costs)
    selected = min(scores, key=lambda p: (scores[p], p))
    return dict(
        selected=selected,
        max_loss=scores,
        ratios=[
            dict(w=w, k=k, relative_to_p1=v) for (w, k), v in sorted(ratios.items())
        ],
    )


def select(screen):
    """Only discovery blocks may choose candidates for the new validation plan."""
    shapes = groups(screen, ["n", "w"])
    require(
        set(shapes) == {(n, w) for n in (16, 32, 48) for w in (1, 4)},
        "incomplete shapes",
    )
    require(len({r["p"] for r in screen}) == 1, "depth changed during ratio scan")
    selection = []
    for (n, w), rows in sorted(shapes.items()):
        points = {str(i) for i in range(n + 1)} | {"direct", "shared"}
        for block in groups(rows, ["seed"]).values():
            require(
                {r["point"] for r in block} == points and len(block) == len(points),
                "incomplete scan",
            )
        require(
            all(
                r["ranks"] == "01"
                and r["length"] == 589824
                and not r["metrics"]
                and r["sample"]
                and r["seconds_cfg"] > 0
                for r in rows
            ),
            "unexpected scan input",
        )
        values = medians(rows, "gib_s")
        g = [values[str(i)] for i in range(n + 1)]
        peak = max(range(n + 1), key=g.__getitem__)
        near = [i for i, y in enumerate(g) if y >= 0.98 * g[peak]]
        candidates = sorted(
            set([0, n]) | {j for i in near for j in (i - 1, i, i + 1) if 0 <= j <= n}
        )
        selection.append(
            dict(
                n=n,
                w=w,
                p=rows[0]["p"],
                k=peak,
                near=near,
                candidates=candidates,
                peak=g[peak],
                direct=values["direct"],
                shared=values["shared"],
            )
        )
    return selection


def separate_depths(screen):
    """Keep a full grid per depth. Never form a curve by taking max over p."""
    results = []
    seeds = {r["seed"] for r in screen}
    for _, part in sorted(groups(screen, ["p"]).items()):
        require(
            all(
                {r["seed"] for r in block} == seeds
                for block in groups(part, ["n", "w"]).values()
            ),
            "missing paired scan seed",
        )
        results.extend(select(part))
    require(results, "empty scan")
    return results


def time_sensitivity(records, seconds=8):
    """Compare a shorter, non-drained prefix with each fully drained reference."""
    errors = []
    bins = seconds * 10
    for record in records:
        spec = record["spec"]
        require(0 < seconds < spec["seconds"], "invalid time prefix")
        row = summarize(record)
        batches = sum(sum(rank["bins_100ms"][:bins]) for rank in record["ranks"])
        rate = batches * spec["length"] * spec["n"] / (seconds * 2**30)
        errors.append((rate / row["gib_s"] - 1) * 100)
    require(errors, "no reference windows")
    absolute = sorted(map(abs, errors))
    return dict(
        windows=len(errors),
        prefix_seconds=seconds,
        signed_median_pct=stats.median(errors),
        absolute_median_pct=stats.median(absolute),
        absolute_p95_pct=absolute[(len(errors) * 95 + 99) // 100 - 1],
        absolute_max_pct=absolute[-1],
    )


def holdout(
    selection, blocks, seed, compare_depth=None, profile=None, constant_share=None
):
    """Freeze k on the screen, resample addresses independently, retain endpoints."""
    if compare_depth is not None:
        require(
            len({row["p"] for row in selection}) == 1,
            "use paired depths or a new control, not both",
        )
    cases = []
    for row in selection:
        n, w, p = row["n"], row["w"], row["p"]
        # Re-evaluate the other depth's frozen peak on this curve, so
        # equal-ratio comparisons do not require reading the holdout first.
        others = [r["k"] for r in selection if (r["n"], r["w"]) == (n, w)]
        if constant_share is not None:
            require(0 <= constant_share <= 1, "invalid constant share")
            others.append(min(range(n + 1), key=lambda k: abs(k - n * constant_share)))
        points = sorted(set(row["candidates"]) | set(others))
        cases.extend(fixed_cases(n, w, p, points))
        cases.append(dict(n=n, w=w, p=p, arm="model"))
        if profile is not None:
            cases.append(
                dict(n=n, w=w, p=p, arm="calibrated", profile=read_profile(profile))
            )
        if compare_depth is not None:
            require(compare_depth != p, "no depth change")
            cases.extend(dict(n=n, w=w, p=compare_depth, k=k) for k in points)
    return blocked(cases, blocks, seed)


def compare(rows, baseline, treatment, label="point"):
    result = paired(rows, baseline, treatment, label)
    return dict(
        blocks=result["blocks"],
        gain_pct=100 * (result["ratio"] - 1),
        lo_pct=100 * (result["lo"] - 1),
        hi_pct=100 * (result["hi"] - 1),
    )


def paired_summary(cell, treatment, baseline):
    sample = [r for r in cell if r["point"] == treatment]
    base = [r for r in cell if r["point"] == baseline]
    require(
        {r["seed"] for r in cell}
        == {r["seed"] for r in sample}
        == {r["seed"] for r in base},
        "unpaired validation",
    )
    return dict(
        point=treatment,
        baseline=baseline,
        gib_s=median(sample, "gib_s"),
        fraction=median(sample, "fraction"),
        baseline_gib_s=median(base, "gib_s"),
        **compare(cell, baseline, treatment),
        p99_ms=median(sample, "p99_ms"),
        p99_change_pct=100
        * (paired(cell, baseline, treatment, "point", "p99_ms")["ratio"] - 1),
        cpu_s_per_gib=median(sample, "cpu_s_per_gib"),
        r0_gib_s=median(sample, "r0_gib_s"),
        r1_gib_s=median(sample, "r1_gib_s"),
    )


def validation_rows(selection, rows, constant_share=None):
    calibrated = any(r["point"] == "calibrated" for r in rows)
    for choice in selection:
        n, w, p, k = (choice[key] for key in ("n", "w", "p", "k"))
        cell = [r for r in rows if (r["n"], r["w"], r["p"]) == (n, w, p)]
        require(cell, "missing validation cell")
        best = str(k)
        pairs = [
            (best, "direct"),
            (best, "shared"),
            (best, "0"),
            ("model", "direct"),
            ("model", "shared"),
            ("model", best),
        ]
        if calibrated:
            pairs.extend(
                ("calibrated", baseline)
                for baseline in ("direct", "shared", best, "model")
            )
            if constant_share is not None:
                fixed = min(range(n + 1), key=lambda k: abs(k - n * constant_share))
                if str(fixed) != best:
                    pairs.append(("calibrated", str(fixed)))
        for treatment, baseline in pairs:
            yield dict(
                n=n,
                w=w,
                p=p,
                screen_k=k,
                **paired_summary(cell, treatment, baseline),
            )


def generalization_rows(rows):
    keys = ["n", "length", "w", "p"]
    fixed = any(r["arm"] == "fixed" for r in rows)
    for values, cell in sorted(groups(rows, keys).items()):
        baselines = ["direct", "shared", "model"]
        if fixed:
            points = {r["point"] for r in cell if r["arm"] == "fixed"}
            require(len(points) == 1, "expected one global fixed control")
            baselines.extend(points)
        for base in baselines:
            yield dict(zip(keys, values)) | paired_summary(cell, "calibrated", base)


def deployment(selection, rows):
    """Freeze a single execution depth from the transfer validation, never TTFT."""
    scores = []
    seeds = {row["seed"] for row in rows}
    require(len(seeds) >= 5, "need five validation blocks")
    for (depth,), chosen in sorted(groups(selection, ["p"]).items()):
        cells = []
        for item in chosen:
            n, w = item["n"], item["w"]
            cell = [r for r in rows if (r["n"], r["w"], r["p"]) == (n, w, depth)]
            require({r["seed"] for r in cell} == seeds, "missing validation seed")
            ratios = {}
            for name, base in [
                ("fixed", str(item["k"])),
                ("direct", "direct"),
                ("shared", "shared"),
                ("original", "model"),
            ]:
                stat = paired(cell, base, "calibrated", "point")
                require(stat["blocks"] == len(seeds), "unpaired model")
                ratios[name] = stat["ratio"]
            cells.append(dict(n=n, w=w, **ratios))
        scores.append(
            dict(
                depth=depth,
                cells=cells,
                **{
                    key: math.exp(stats.mean(math.log(r[key]) for r in cells))
                    for key in ("fixed", "direct", "shared", "original")
                },
            )
        )
    peak = max(s["fixed"] for s in scores)
    selected = min(s["depth"] for s in scores if peak / s["fixed"] < 1.01)
    return dict(selected=selected, scores=scores)


def verify_profile(root, phase, expected):
    count = 0
    for record in replay(root, phase):
        spec = record["spec"]
        if spec["arm"] == "calibrated":
            count += 1
            require(spec["profile"] == expected, "changed calibrated parameters")
    require(count, "missing calibrated arm")


def rollup(rows):
    keys = ["phase", "ranks", "n", "length", "w", "point", "p", "metrics", "sample"]
    if any("shift" in r for r in rows):
        rows = [dict(r, shift=r.get("shift", "")) for r in rows]
        keys.append("shift")
    fields = [
        "gib_s",
        "steady_gib_s",
        "fraction",
        "p99_ms",
        "cpu_s_per_gib",
        "donor_tx",
        "recv_rx",
        "send_tx",
        "nic_ratio",
        "wire_skew",
        "relay_skew",
        "flow_0_gib_s",
        "flow_1_gib_s",
    ]
    fields.extend(
        f"{key}_mlx5_{i}" for key in ("recv_rx", "send_tx") for i in range(4, 8)
    )
    fields.extend(
        f"r{i}_{field}"
        for i in (0, 1)
        for field in (
            "gib_s",
            "fraction",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "feedback",
            "peak",
            "wait_mean",
            "active_mean",
            "rdma_mean",
            "nvlink_mean",
            "wait_us",
            "active_us",
            "rdma_us",
            "nvlink_us",
        )
    )
    fields.extend(f"pcie_rx_{i}_kB_s" for i in range(4))
    for key, part in sorted(groups(rows, keys).items()):
        rates = [r["gib_s"] for r in part]
        out = dict(zip(keys, key))
        out.update(blocks=len(part), min_gib_s=min(rates), max_gib_s=max(rates))
        for field in fields:
            if all(field in r for r in part):
                out[field] = round(median(part, field), 7)
        yield out


def depth_effects(choices, rows):
    for (n, w), cell in sorted(groups(choices, ["n", "w"]).items()):
        if len(cell) == 1:
            continue
        require(len(cell) == 2, "expected two frozen depths")
        a, b = sorted(cell, key=lambda x: x["p"])
        held = [r for r in rows if (r["n"], r["w"]) == (n, w)]
        for ka, kb in dict.fromkeys(
            [(a["k"], b["k"]), (a["k"], a["k"]), (b["k"], b["k"])]
        ):
            pair = [
                r
                for r in held
                if (r["p"], r["point"]) in [(a["p"], str(ka)), (b["p"], str(kb))]
            ]
            yield dict(
                n=n,
                w=w,
                p_a=a["p"],
                p_b=b["p"],
                k_a=ka,
                k_b=kb,
                gib_s_a=median([r for r in pair if r["p"] == a["p"]], "gib_s"),
                gib_s_b=median([r for r in pair if r["p"] == b["p"]], "gib_s"),
                **compare(pair, a["p"], b["p"], "p"),
            )


def analyze(root, output):
    output.mkdir(exist_ok=True, parents=True)
    phases = load(root / "archives.json")
    rows = {p: list(windows(root, p)) for p in phases}
    all_rows = [r for part in rows.values() for r in part if r["seconds_cfg"] > 0]
    write_csv(output / "points.csv", list(rollup(all_rows)))
    if "mixed" in rows and "mixsupply" in rows:
        drift = time_sensitivity(
            r for phase in ("mixed", "mixsupply") for r in replay(root, phase)
        )
        (output / "time_sensitivity.json").write_text(
            json.dumps(drift, indent=2) + "\n"
        )
    if "mixed" in rows and "mixwide" in rows:
        control = choose_depth(rows["mixed"], rows["mixwide"])
        (output / "depth_choice.json").write_text(json.dumps(control, indent=2) + "\n")
        if "ratio" in rows and len({r["p"] for r in rows["ratio"]}) == 2:
            require(
                {r["p"] for r in rows["ratio"]} == {1, control["selected"]},
                "unexpected second depth",
            )
    if "ratio" in rows:
        selection = separate_depths(rows["ratio"])
        (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
        if "validation" in rows:
            from bandwidth_calibrate import calibrate

            check = [
                r
                for phase, rr in rows.items()
                if phase.startswith("validation")
                for r in rr
            ]
            require(
                {r["seed"] for r in check}.isdisjoint(
                    {r["seed"] for r in rows["ratio"]}
                ),
                "validation must be independent",
            )
            constant_share = None
            if any(r["point"] == "calibrated" for r in check):
                trained = calibrate(rows["ratio"])
                for phase in rows:
                    if phase.startswith("validation") or phase == "generalization":
                        verify_profile(root, phase, trained["profile"])
                (output / "calibration.json").write_text(
                    json.dumps(trained, indent=2, allow_nan=False) + "\n"
                )
                constant = trained["models"]["constant"]["profile"]
                constant_share = constant["isolated"]["share"]
                decision = deployment(selection, check)
                (output / "deployment.json").write_text(
                    json.dumps(decision, indent=2, allow_nan=False) + "\n"
                )
            write_csv(
                output / "validation.csv",
                list(validation_rows(selection, check, constant_share)),
            )
            effects = list(depth_effects(selection, check))
            if effects:
                write_csv(output / "depth_effects.csv", effects)
            if "generalization" in rows:
                from bandwidth_calibrate import constant_control

                new = rows["generalization"]
                require(
                    constant_share is not None
                    and {r["p"] for r in new} == {decision["selected"]},
                    "unexpected generalization depth",
                )
                require(
                    {r["seed"] for r in new}.isdisjoint(
                        {r["seed"] for r in rows["ratio"] + check}
                    ),
                    "reused validation data",
                )
                for record in replay(root, "generalization"):
                    spec = record["spec"]
                    if spec["arm"] == "fixed":
                        control = constant_control(
                            spec["n"], spec["length"], constant_share
                        )
                        require(
                            all(spec[key] == v for key, v in control.items()),
                            "global share differs from training",
                        )
                write_csv(output / "generalization.csv", list(generalization_rows(new)))
                if "switch" in rows:
                    from bandwidth_switch import analyze as analyze_switch

                    analyze_switch(root, output, fitted=output)
    print("verified", sum(map(len, rows.values())), "windows in", len(rows), "phases")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    pack = sub.add_parser("pack")
    pack.add_argument("source", type=Path)
    pack.add_argument("output", type=Path)
    pack.add_argument("phases", nargs="+")
    audit = sub.add_parser("analyze")
    audit.add_argument("root", type=Path)
    audit.add_argument("output", type=Path)
    plan = sub.add_parser("holdout")
    plan.add_argument("screen", type=Path)
    plan.add_argument("output", type=Path)
    plan.add_argument("--blocks", type=int, default=5)
    plan.add_argument("--seed", type=int, default=61280)
    plan.add_argument("--compare-depth", type=int)
    plan.add_argument("--profile", type=Path, help="also validate this frozen model")
    plan.add_argument("--constant-share", type=float, help="one global fixed control")
    plan.add_argument("--warm-s", type=int, default=5)
    plan.add_argument("--seconds", type=int, default=15)
    opts = cli.parse_args()
    if opts.mode == "pack":
        archive(opts.source, opts.output, opts.phases)
    elif opts.mode == "analyze":
        analyze(opts.root, opts.output)
    else:
        rows = [summarize(r) for r in read_records(opts.screen)]
        selection = separate_depths(rows)
        print(json.dumps(selection, indent=2))
        plan = holdout(
            selection,
            opts.blocks,
            opts.seed,
            opts.compare_depth,
            opts.profile,
            opts.constant_share,
        )
        require(
            opts.blocks > 0 and opts.seconds > 0 and opts.warm_s >= 0,
            "invalid validation length",
        )
        for case in plan:
            case.update(warm_s=opts.warm_s, seconds=opts.seconds)
        require(
            {r["seed"] for r in plan}.isdisjoint({r["seed"] for r in rows}),
            "reused seeds",
        )
        opts.output.write_text(json.dumps(plan, indent=2) + "\n")


if __name__ == "__main__":
    main()
