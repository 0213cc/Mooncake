"""Match remote SGLang Store sessions by exact request membership on both TP ranks."""

import argparse
import csv
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from statistics import mean

from analyze import read_shards
from bandwidth_open import NS, PLAN_SHA256, WINDOWS, audit_schedule, buckets
from prefix_archive import load
from prefix_summary import LAYERS, LAYER_BYTES, records, require


def rank_sessions(rows, cases, sessions, layers):
    """A session is complete when all pages of each participating input were read."""
    owner = {key: c["prompt"] for c in cases for key in c["keys"]}
    starts = defaultdict(list)
    for r in rows:
        starts[r["prompt"]].append((r["send_ns"], r["index"]))
    require(
        all(times == sorted(times) for times in starts.values()),
        "Reordered prefix reuse",
    )
    by_request = {}
    timeline = iter(layers)
    for end, keys in sessions:
        spans = list(islice(timeline, LAYERS))
        require(
            keys
            and len(set(keys)) == len(keys)
            and len(spans) == LAYERS
            and all(
                a <= b <= end and n == len(keys) * LAYER_BYTES and u == 0
                for a, b, n, u in spans
            ),
            "Session and layer trace disagree",
        )
        full = True
        members = []
        for p, count in Counter(owner[k] for k in keys).items():
            where = bisect_right(starts[p], (end, len(rows))) - 1
            require(where >= 0, "Unattributed read")
            start, i = starts[p][where]
            require(
                start <= spans[0][0] and end <= rows[i]["end_ns"],
                "Read outside request lifetime",
            )
            full &= count == len(cases[p]["keys"])
            members.append(i)
        group = tuple(sorted(members))
        cost = sum(b - a for a, b, _, _ in spans) / 1e6
        record = (group, cost, spans[0][0], spans[-1][1])
        for i in group:
            # Split or partially cached sessions do not enter the matched subset.
            by_request[i] = record if full and i not in by_request else None
    require(next(timeline, None) is None, "Extra layer observations")
    return by_request


def read(path, cases):
    rows = audit_schedule(list(read_shards(path, "requests")), cases)
    require(load(path / "window.json")["plan"] == PLAN_SHA256, "Wrong workload")
    bounds = []
    for seconds, _ in WINDOWS:
        bounds.append(seconds * NS + (bounds[-1] if bounds else 0))
    ranks = [
        rank_sessions(
            rows,
            cases,
            records(path / f"sessions-{r}.jsonl.gz"),
            read_shards(path, f"layers-{r}"),
        )
        for r in (0, 1)
    ]
    for row in rows:
        i = row["index"]
        a, b = (rank.get(i) for rank in ranks)
        row["window"] = bisect_right(bounds, row["offset_ns"])
        row["rate"] = WINDOWS[row["window"]][1]
        row["group"] = None
        if a and b and a[0] == b[0]:
            row["group"] = a[0]
            row["store_ms"] = max(a[1], b[1])
            row["rank0_begin_ns"] = a[2]
            row["begin_ns"] = min(a[2], b[2])
            row["finish_ns"] = max(a[3], b[3])
            # The client uses a monotonic timer. Map the first token to the
            # host clock with the adjacent time.time_ns() taken at dispatch.
            row["first_ns"] = row["send_ns"] + round(row["ttft_ms"] * 1e6)
            row["before_ms"] = (row["begin_ns"] - row["send_ns"]) / 1e6 - row[
                "queue_ms"
            ]
            row["gap_ms"] = (row["finish_ns"] - row["begin_ns"]) / 1e6 - row["store_ms"]
            row["after_ms"] = row["ttft_ms"] - (row["finish_ns"] - row["send_ns"]) / 1e6
    return rows


def describe(a, b):
    require(len(a) == len(b) > 0, "Mismatched request count")
    for x, y in zip(a, b, strict=True):
        require(
            all(
                x[k] == y[k]
                for k in ("input_sha", "index", "offset_ns", "pages", "window")
            ),
            "Changed request",
        )
    shared = [
        (x, y)
        for x, y in zip(a, b, strict=True)
        if x["group"] and x["group"] == y["group"]
    ]

    def different(rows):
        return sum(x["output_sha"] != y["output_sha"] for x, y in rows)

    report = dict(
        requests=len(a),
        same_complete=len(shared),
        different=different(zip(a, b)),
        different_same_complete=different(shared),
    )
    for side, data, j in (("base", a, 0), ("test", b, 1)):
        observed = [pair[j] for pair in shared]
        for key in ("ttft_ms", "queue_ms"):
            report[side + "_" + key] = mean(r[key] for r in data)
        report[side + "_incomplete"] = sum(r["group"] is None for r in data)
        report[side + "_merged"] = sum(
            bool(r["group"] and len(r["group"]) > 1) for r in data
        )
        for key in (
            "ttft_ms",
            "queue_ms",
            "before_ms",
            "store_ms",
            "gap_ms",
            "after_ms",
        ):
            report[side + "_matched_" + key] = (
                mean(r[key] for r in observed) if shared else None
            )
    return report


def analyze(root):
    cases = load(root / "snapshot/prompts.json")
    summary = load(root / "summary.json")
    for block_index, block in enumerate(load(root / "order.json")):
        runs = {arm: read(root / name, cases) for arm, name in block.items()}
        for key, expected in summary["deltas"].items():
            test, base = key.split("_vs_")
            for (name, a), (other, b) in zip(
                buckets(runs[base]), buckets(runs[test]), strict=True
            ):
                stats = describe(a, b)
                require(
                    name == other
                    and abs(
                        stats["test_ttft_ms"]
                        - stats["base_ttft_ms"]
                        - expected[name]["deltas_ms"][block_index]
                    )
                    < 1e-7,
                    "Paired TTFT differs",
                )
                yield dict(base=block[base], test=block[test], cohort=name, **stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    entries = list(analyze(args.root))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
