"""Describe overlap and batching for matching, complete TP2 Store sessions."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from bandwidth_open import buckets, load, records, require
from bandwidth_prefill import annotate, idle
from bandwidth_sessions import read

FIELDS = ("ttft_ms", "queue_ms", "before_ms", "store_ms", "gap_ms", "after_ms")


def matched(a, b):
    require(
        len(a) == len(b)
        and all(
            x["input_sha"] == y["input_sha"] and x["index"] == y["index"]
            for x, y in zip(a, b, strict=True)
        ),
        "Different input ledgers",
    )
    shared = [
        (x, y)
        for x, y in zip(a, b, strict=True)
        if x["group"] and x["group"] == y["group"]
    ]
    single = [(x, y) for x, y in shared if len(x["group"]) == 1]
    joint = [(x, y) for x, y in shared if len(x["group"]) > 1]
    isolated = [(x, y) for x, y in single if idle(x) and idle(y)]
    return {"joint": joint, "single": single, "isolated": isolated}


def summarize(pairs):
    # The two members of a joint prefill each experienced the same read.
    # Do not treat these rows as independent experimental units.
    values = dict(
        requests=len(pairs),
        different=sum(x["output_sha"] != y["output_sha"] for x, y in pairs),
    )
    for i, arm in enumerate(("base", "test")):
        for key in FIELDS:
            values[f"{arm}_{key}"] = mean(p[i][key] for p in pairs) if pairs else None
    return values


def analyze(root):
    cases = load(root / "snapshot/prompts.json")
    summary = load(root / "summary.json")
    for block in load(root / "order.json"):
        data = {}
        for arm, name in block.items():
            rows = read(root / name, cases)
            annotate(rows, records(root / name / "prefill.jsonl.gz"))
            data[arm] = dict(buckets(rows))
        for key in summary["deltas"]:
            test, base = key.split("_vs_")
            for cohort, rows in data[base].items():
                groups = matched(rows, data[test][cohort])
                for group, pairs in groups.items():
                    yield dict(
                        base=block[base],
                        test=block[test],
                        cohort=cohort,
                        group=group,
                        **summarize(pairs),
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    entries = list(analyze(args.root))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(entries[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(entries)
