"""Generate reproducible, paired TENT bandwidth measurement plans."""

import argparse
import itertools
import json
import random
from pathlib import Path


def blocked(cases, repeats, seed):
    """Shuffle within each repeated block and use identical addresses within it."""
    rng = random.Random(seed)
    out = []
    for block in range(repeats):
        rows = list(cases)
        rng.shuffle(rows)
        for row in rows:
            out.append(dict(row, block=block, seed=seed + block))
    return out


def p0():
    def case(**kw):
        return dict(
            dict(warm_s=0, seconds=0, seed=9012, p=4, sample=False, metrics=True), **kw
        )

    cases = [
        case(arm="direct", k=0),
        case(arm="shared", k=0),
        case(k=0),
        case(k=24),
        case(k=36),
        case(k=48),
        case(p=1),
        case(p=8),
        case(p=8, n=96, w=8),
        case(p=1, ranks=[0]),
        case(p=2, ranks=[1]),
        case(arm="model"),
        case(arm="limited"),
        case(n=32, merge=True, k=16),
        case(
            n=1, length=(9 << 20) + 123, fraction=0.5, relay_bytes=9 << 19, merge=True
        ),
    ]
    for size in [
        1,
        65535,
        65536,
        65537,
        (4 << 20) - 1,
        4 << 20,
        (4 << 20) + 1,
        (9 << 20) + 123,
        27 << 20,
    ]:
        cases.append(case(length=size, n=1))
    return cases


def depth_cases(depths, windows, ranks):
    return [
        dict(p=p, w=w, ranks=list(map(int, rank)))
        for rank, w, p in itertools.product(ranks, windows, depths)
    ]


def fixed_cases(n, w, depth, ks):
    rows = [dict(arm=arm, k=0) for arm in ("direct", "shared")]
    rows.extend(dict(arm="fixed", k=k) for k in ks)
    return [dict(row, n=n, w=w, p=depth) for row in rows]


def build(args):
    if args.phase == "p0":
        return p0()
    if args.phase == "depth":
        rows = depth_cases(args.depths, args.windows, args.ranks)
    elif args.phase == "workers":
        # First isolate concurrency at p=1. Then keep A*p=8 at different
        # levels of CPU parallelism, and check deeper windows at A=1,2,4.
        rows = [
            dict(assigned_workers=a, p=p, w=w)
            for w in args.windows
            for a, p in (
                [(a, 1) for a in range(1, 9)]
                + [(1, 8), (2, 4), (4, 2), (1, 16), (2, 8), (4, 4)]
            )
        ]
    elif args.phase == "mixed":
        rows = [
            dict(p=p, w=w, k=k)
            for w, k, p in itertools.product(args.windows, args.k, args.depths)
        ]
    elif args.phase == "paths":
        from bandwidth_run import PATHS

        if len(args.depths) != 1:
            raise ValueError("freeze one depth for diagnostic routes")
        rows = [
            dict(
                p=args.depths[0],
                w=w,
                n=n,
                length=size,
                path=path,
                ranks=list(map(int, ranks)),
            )
            for ranks, w, path in itertools.product(args.ranks, args.windows, PATHS)
            for n, size in ([(1, 18 << 20)] if not args.scatter else [(48, 589824)])
            if not (args.scatter and path == "V")
        ]
    elif args.phase == "asymmetric":
        if len(args.depths) != 1:
            raise ValueError("freeze one depth for rank-specific ratios")
        rows = [
            dict(p=args.depths[0], n=48, w=w, ks=[k0, k1])
            for w, k0, k1 in itertools.product(
                args.windows, range(0, 49, 12), range(0, 49, 12)
            )
        ]
    elif args.phase in ("ratio", "paired-ratio"):
        required = 2 if args.phase == "paired-ratio" else 1
        if len(args.depths) != required or len(set(args.depths)) != required:
            raise ValueError(f"freeze {required} distinct depth(s) for the ratio scan")
        rows = []
        for n, w, p in itertools.product(args.counts, args.windows, args.depths):
            rows.extend(fixed_cases(n, w, p, range(n + 1)))
    else:
        raise ValueError("unknown phase")
    for row in rows:
        row.update(
            warm_s=args.warm_s,
            seconds=args.seconds,
            chunks=args.chunks,
            metrics=args.metrics,
            sample=not args.no_sample,
        )
    return blocked(rows, args.blocks, args.seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=[
            "p0",
            "depth",
            "mixed",
            "ratio",
            "paired-ratio",
            "paths",
            "asymmetric",
            "workers",
        ],
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--windows", type=int, nargs="+", default=[4])
    parser.add_argument("--counts", type=int, nargs="+", default=[16, 32, 48])
    parser.add_argument("--k", type=int, nargs="+", default=[12, 24, 36])
    parser.add_argument(
        "--ranks", nargs="+", choices=["0", "1", "01"], default=["0", "1", "01"]
    )
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--seed", type=int, default=4200)
    parser.add_argument("--chunks", type=int, default=128)
    parser.add_argument("--warm-s", type=float, default=5)
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--metrics", action="store_true")
    parser.add_argument("--no-sample", action="store_true")
    parser.add_argument(
        "--scatter",
        action="store_true",
        help="Use 48 disjoint 576 KiB READs in the path controls",
    )
    options = parser.parse_args()
    options.output.write_text(json.dumps(build(options), indent=2) + "\n")
