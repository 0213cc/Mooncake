"""Compare per-rank NVLink TX with the two endpoints of the frozen split model.

The comparison uses Store call sizes, not request lengths. It is a consistency
check on window totals. It does not reconstruct per-call policy decisions.
"""

import argparse
from collections import Counter
from pathlib import Path

from analyze import read_shards
from bandwidth_comparisons import checked
from bandwidth_open import LAYER_BYTES, load, require, sha256
from bandwidth_share import PROFILES, write_csv


def nearest(count, line):
    """All remote ranges in this experiment fit one chunk and are indivisible."""
    target = max(0, count * LAYER_BYTES * line["share"] - line["offset_bytes"])
    full, tail = divmod(target, LAYER_BYTES)
    return int(full) + int(2 * tail > LAYER_BYTES)


def replay(sizes, profile, sent):
    total = sum(n * k for n, k in sizes.items()) * LAYER_BYTES
    require(
        total > 0 and sent >= 0 and all(n > 0 and k > 0 for n, k in sizes.items()),
        "Empty or invalid traffic",
    )
    isolated = sustained = changed = 0
    signs = set()
    if profile is not None:
        for n, k in sizes.items():
            a = nearest(n, profile["isolated"])
            b = nearest(n, profile["pipelined"])
            isolated += k * a * LAYER_BYTES
            sustained += k * b * LAYER_BYTES
            if a != b:
                signs.add(a > b)
                changed += k
    return dict(
        layer_calls=sum(sizes.values()),
        distinct_splits=changed,
        monotone_across_sizes=len(signs) <= 1,
        remote_bytes=total,
        isolated_bytes=isolated,
        sustained_bytes=sustained,
        donor_tx_bytes=sent,
        isolated_tx_error_bytes=sent - isolated,
        sustained_tx_error_bytes=sent - sustained,
    )


def histogram(spans):
    sizes = Counter()
    previous = 0
    for start, end, n, unknown in spans:
        require(
            previous <= start < end and n > 0 and n % LAYER_BYTES == 0 and unknown == 0,
            "Overlapping calls or incomplete remote ranges",
        )
        sizes[n // LAYER_BYTES] += 1
        previous = end
    return sizes


def analyze(root):
    report, blocks = checked(root, None)
    require("pooled" in report, "Expected a serving replay")
    profiles = dict(direct=None, shared=None)
    for arm in ("fixed", "relay"):
        if arm not in blocks[0]:
            continue
        path = root / f"{arm}.json"
        if arm == "relay" and not path.exists():
            path = root / "profile.json"
        require(sha256(path) == PROFILES[arm], "Unexpected profile")
        profiles[arm] = load(path)
    for i, block in enumerate(blocks, 1):
        for arm, name in block.items():
            run = report["arms"][name]
            sent = run["hardware"]["donor_tx_bytes"]
            require(len(sent) == 2, "Unexpected donor count")
            counts = Counter()
            rows = []
            for rank in (0, 1):
                sizes = histogram(read_shards(root / name, f"layers-{rank}"))
                counts.update(sizes)
                rows.append(
                    dict(
                        study=root.name,
                        block=i,
                        arm=arm,
                        run=name,
                        rank=rank,
                        **replay(sizes, profiles[arm], sent[rank]),
                    )
                )
            require(
                {str(k): v for k, v in counts.items()}
                == run["layer_calls_by_remote_pages"],
                "Different layer sizes",
            )
            volumes = [r["remote_bytes"] for r in rows]
            if "rank_bytes" in run:
                require(volumes == run["rank_bytes"], "Per-rank byte count changed")
            else:
                require(
                    sum(volumes) == run["remote_bytes"], "Remote byte count changed"
                )
            yield from rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    write_csv(args.output, [row for d in args.folders for row in analyze(d)])
