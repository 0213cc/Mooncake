"""Fit byte allocations from a complete fixed-share training grid. No serving inputs."""

import argparse
import json
import statistics
from pathlib import Path

from bandwidth_config import CHUNK_BYTES, read_profile
from bandwidth_plan import blocked
from bandwidth_study import medians, separate_depths
from bandwidth_summary import groups, read_records, require, summarize

MIB = 1 << 20
ALIGNMENT = MIB // 16


def curves(rows):
    """One independent rate curve per training shape, window and execution depth."""
    separate_depths(rows)
    data = []
    for (n, w, p), cell in sorted(groups(rows, ["n", "w", "p"]).items()):
        require(len({row["seed"] for row in cell}) >= 3, "need three screening blocks")
        rates = medians(cell, "gib_s")
        grid = tuple(rates[str(k)] for k in range(n + 1))
        require(min(grid) > 0, "non-positive goodput")
        data.append(
            dict(
                n=n,
                w=w,
                p=p,
                length=cell[0]["length"],
                peak=max(grid),
                grid=grid,
                direct=rates["direct"],
                shared=rates["shared"],
            )
        )
    return data


def owners(line, cell):
    """Replay the nearest-owner rule at either endpoint, breaking ties down."""
    size = cell["length"]
    goal = max(0, line["share"] * size * cell["n"] - line["offset_bytes"])
    # All slopes are multiples of 1/64 and input bytes fit exactly in binary64.
    whole, tail = divmod(goal, size)
    return int(whole) + int(2 * tail > size)


def evaluate(data, isolated, pipelined):
    """Score only trained steady-state endpoints. The real policy sees live queues."""
    results = []
    for cell in data:
        line = isolated if cell["w"] == 1 else pipelined
        k = owners(line, cell)
        rate = cell["grid"][k]
        results.append(
            dict(
                n=cell["n"],
                w=cell["w"],
                p=cell["p"],
                k=k,
                gib_s=rate,
                loss=1 - rate / cell["peak"],
                vs_direct=rate / cell["direct"] - 1,
                vs_shared=rate / cell["shared"] - 1,
            )
        )
    losses = [r["loss"] for r in results]
    return dict(
        maximum_loss=max(losses),
        mean_loss=statistics.mean(losses),
        cells=results,
    )


def fit_line(data, constant=False):
    """Exhaust the same finite search space on every supplied set of curves."""
    require(data, "empty calibration group")
    shapes = sorted({(c["n"], c["length"]) for c in data})
    limit = max(n * length for n, length in shapes)
    winner = None
    for step in range(65):
        slope = step / 64
        stop = 0 if constant else int(slope * limit)
        for offset in range(0, stop + 1, MIB // 4):
            line = dict(share=slope, offset_bytes=offset)
            ks = [owners(line, c) for c in data]
            losses = [1 - c["grid"][k] / c["peak"] for c, k in zip(data, ks)]
            # Equal integer allocations may come from many lines. Choose
            # the one furthest from a rounding boundary, then the least offset.
            margin = min(
                abs((slope * n - offset / length) % 1 - 0.5)
                if slope * n > offset / length
                else 0.5
                for n, length in shapes
            )
            score = (max(losses), sum(losses), sum(ks), -margin, offset, step)
            if winner is None or score < winner[0]:
                winner = (score, line)
    return winner[1]


def fit(data):
    fixed = fit_line(data, constant=True)
    single = fit_line(data)
    isolated, pipelined = [fit_line([c for c in data if c["w"] == w]) for w in (1, 4)]
    models = {}
    for name, first, second in (
        ("constant", fixed, fixed),
        ("single", single, single),
        ("two", isolated, pipelined),
    ):
        models[name] = dict(
            profile=read_profile(
                dict(
                    version=2,
                    split_alignment=ALIGNMENT,
                    isolated=first,
                    pipelined=second,
                )
            ),
            **evaluate(data, first, second),
        )
    # Keep the simpler alternative if both losses differ by at most 1 pp.
    best = min(models.values(), key=lambda m: (m["maximum_loss"], m["mean_loss"]))
    name = next(
        name
        for name, m in models.items()
        if all(m[key] <= best[key] + 0.01 for key in ("maximum_loss", "mean_loss"))
    )
    return dict(choice=name, models=models, profile=models[name]["profile"])


def calibrate(rows):
    data = curves(rows)
    result = fit(data)
    result["training_seeds"] = sorted({r["seed"] for r in rows})
    # These are diagnostics of extrapolation across byte sizes, not new runs.
    result["held_out_sizes"] = []
    for n in sorted({c["n"] for c in data}):
        refit = fit([c for c in data if c["n"] != n])
        profile = refit["profile"]
        result["held_out_sizes"].append(
            dict(
                n=n,
                choice=refit["choice"],
                profile=profile,
                **evaluate(
                    [c for c in data if c["n"] == n],
                    profile["isolated"],
                    profile["pipelined"],
                ),
            )
        )
    return result


def constant_control(n, length, share):
    """Resolve a fixed share to the feasible byte count expected in every batch."""
    require(0 <= share <= 1, "invalid constant share")
    if length <= CHUNK_BYTES:
        k = owners(dict(share=share, offset_bytes=0), dict(n=n, length=length))
        return dict(k=k, fraction=share)
    require(n == 1, "fixed control for a multi-chunk read expects a single owner")
    # The fixed arm uses the v1 alignment. A split must leave a suffix of at
    # least one alignment unit. The full owner is also a legal choice.
    target = length * share
    limit = (length - ALIGNMENT) // ALIGNMENT
    lo = min(limit, int(target // ALIGNMENT))
    choices = (lo * ALIGNMENT, min(lo + 1, limit) * ALIGNMENT, length)
    amount = min(choices, key=lambda size: (abs(size - target), size))
    return dict(k=int(amount > 0), fraction=share, relay_bytes=amount)


def generalization(profile, depth, seeds, blocks, seconds, shapes, constant_share=None):
    """Predeclare independent input sizes and an intermediate offered load."""
    require(depth > 0 and seconds > 0 and blocks > 0, "invalid plan")
    profile = read_profile(profile)
    cases = []
    for n, kib, w in shapes:
        require(
            n > 0
            and kib > 0
            and w > 0
            and not (kib == 576 and n in (16, 32, 48) and w in (1, 4)),
            "expected a new load",
        )
        for arm in ("direct", "shared", "model", "calibrated"):
            c = dict(
                n=n, length=kib * 1024, w=w, arm=arm, p=depth, warm_s=5, seconds=seconds
            )
            if arm == "calibrated":
                c["profile"] = profile
            cases.append(c)
        if constant_share is not None:
            cases.append(
                dict(
                    n=n,
                    length=kib * 1024,
                    w=w,
                    arm="fixed",
                    p=depth,
                    warm_s=5,
                    seconds=seconds,
                    **constant_control(n, kib * 1024, constant_share),
                )
            )
    require(cases and len(shapes) == len(set(shapes)), "missing or duplicated input")
    return blocked(cases, blocks, seeds)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    train = sub.add_parser("fit")
    train.add_argument("screen", type=Path)
    train.add_argument("profile", type=Path)
    test = sub.add_parser("generalize")
    test.add_argument("profile", type=Path)
    test.add_argument("output", type=Path)
    test.add_argument("--depth", type=int, required=True)
    test.add_argument("--blocks", type=int, default=5)
    test.add_argument("--seed", type=int, default=72720)
    test.add_argument("--seconds", type=int, default=8)
    test.add_argument(
        "--constant-share", type=float, help="training-only constant control"
    )
    test.add_argument(
        "--shape",
        nargs=3,
        type=int,
        action="append",
        required=True,
        metavar=("N", "KiB", "W"),
    )
    args = cli.parse_args()
    if args.mode == "fit":
        result = calibrate([summarize(r) for r in read_records(args.screen)])
        print(json.dumps(result, indent=2, allow_nan=False))
        args.profile.write_text(json.dumps(result["profile"], indent=2) + "\n")
    else:
        plan = generalization(
            args.profile,
            args.depth,
            args.seed,
            args.blocks,
            args.seconds,
            list(map(tuple, args.shape)),
            args.constant_share,
        )
        args.output.write_text(json.dumps(plan, indent=2) + "\n")


if __name__ == "__main__":
    main()
