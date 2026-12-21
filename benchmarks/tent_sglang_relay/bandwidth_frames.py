"""Check first-token measurements against cumulative SGLang SSE frame lengths."""

import argparse
from pathlib import Path
from statistics import mean

from analyze import read_shards
from bandwidth_arrivals import COUNT, DECODE
from bandwidth_batch import CONTROLS, order
from bandwidth_http import check_http
from bandwidth_open import load, require
from bandwidth_share import write_csv

EXPECTED = [[i, i] for i in range(1, DECODE + 1)]


def first(row):
    return row["frame_counts"][0] == [1, 1]


def strict(row):
    return row["frame_counts"] == EXPECTED


def summary(rows):
    lists = [r["frame_counts"] for r in rows]
    return dict(
        inputs=len(rows),
        first_longer=sum(r[0][1] > r[0][0] for r in lists),
        ever_longer=sum(any(k > n for n, k in r) for r in lists),
        longer_frames=sum(k > n for r in lists for n, k in r),
        skipped_steps=sum(len(r) < DECODE for r in lists),
        strict=sum(map(strict, rows)),
    )


def selections(left, right):
    pairs = list(zip(left, right, strict=True))
    require(
        len(pairs) % 2 == 0
        and all(
            all(a[k] == b[k] for k in ("index", "offset_ns", "input_sha", "spacing"))
            for a, b in pairs
        ),
        "Unmatched inputs",
    )
    require(
        all(
            a["index"] % 2 == 0
            and b["index"] == a["index"] + 1
            and a["offset_ns"] == b["offset_ns"]
            for a, b in zip(left[::2], left[1::2], strict=True)
        ),
        "Incomplete pair",
    )
    yield "all", pairs
    yield "first", [(a, b) for a, b in pairs if first(a) and first(b)]
    yield "strict", [(a, b) for a, b in pairs if strict(a) and strict(b)]
    yield (
        "both_first",
        [
            pair
            for i in range(0, len(pairs), 2)
            if all(first(row) for pair in pairs[i : i + 2] for row in pair)
            for pair in pairs[i : i + 2]
        ],
    )


def analyze(root):
    runs, comparisons = [], []
    report = load(root / "summary.json")
    require(load(root / "order.json") == order(), "Wrong HTTP experiment")
    for i, block in enumerate(order(), 1):
        groups = {}
        for arm, name in block.items():
            path = root / name
            rows = sorted(read_shards(path, "requests"), key=lambda r: r["index"])
            check_http(rows, load(path / "window.json"))
            require(
                [r["index"] for r in rows] == list(range(4 * COUNT)),
                "Missing or duplicate stream",
            )
            for code in "BP":
                subset = [r for r in rows if r["spacing"] == code]
                require(len(subset) == 2 * COUNT, "Missing API inputs")
                groups[arm, code] = subset
                runs.append(
                    dict(block=i, arm=arm, run=name, spacing=code, **summary(subset))
                )
        for base, test in CONTROLS:
            change = report["deltas"][test + "_vs_" + base]
            for code in "BP":
                for cut, pairs in selections(groups[base, code], groups[test, code]):
                    diff = (
                        mean(b["ttft_ms"] - a["ttft_ms"] for a, b in pairs)
                        if pairs
                        else None
                    )
                    if cut == "all":
                        require(
                            abs(diff - change[code]["deltas_ms"][i - 1]) < 1e-7,
                            "Different published TTFT",
                        )
                    comparisons.append(
                        dict(
                            block=i,
                            base=base,
                            test=test,
                            spacing=code,
                            cut=cut,
                            inputs=len(pairs),
                            delta_ms=diff,
                        )
                    )
    return runs, comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    runs, effects = analyze(args.root)
    write_csv(args.dest / "frames.csv", runs)
    write_csv(args.dest / "frame-sensitivity.csv", effects)
