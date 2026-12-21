"""Descriptive output consistency checks on the archived serving runs."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from adaptive_load_summary import full_batches
from analyze import read_shards
from bandwidth_sensitivity import PAIRS
from prefix_summary import records, require


def read_run(folder, natural):
    rows = list(read_shards(folder, "requests"))
    if natural:
        rows.sort(key=lambda r: r["index"])
        check = json.loads((folder / "serial.json").read_text())
        require([r["index"] for r in rows] == list(range(5760)), "Missing arrivals")
        require(len(check) == 12, "Incomplete serial control")
        complete = None
    else:
        check = records(folder / "isolated/requests.jsonl.gz")
        require(len(rows) == 7200 and len(check) == 108, "Incomplete paired run")
        complete = full_batches(
            rows, [list(read_shards(folder, f"layers-{i}")) for i in (0, 1)]
        )
    return rows, check, complete


def signature(rows):
    # This records observed launch timestamps, not kernel-level batch membership.
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        stamp = row["forward_entry_s"]
        if stamp is not None:
            groups[stamp].append(i)
    return {i: tuple(v) for v in groups.values() for i in v}


def compare(left, right):
    a, ca, full_a = left
    b, cb, full_b = right
    require((full_a is None) == (full_b is None), "Mixed workloads")
    natural = full_a is None
    require(len(a) == len(b) and len(ca) == len(cb), "Truncated run")
    same_control = 0
    for x, y in zip(ca, cb, strict=True):
        require(x["input_sha"] == y["input_sha"], "Unpaired control")
        same_control += x["output_sha"] == y["output_sha"]
    out = Counter()
    sa, sb = signature(a), signature(b)
    ids = ("index", "offset_ns") if natural else ("batch_id", "target", "repeat")
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        require(
            all(x[key] == y[key] for key in ("input_sha", *ids)), "Unpaired arrival"
        )
        mismatch = int(x["output_sha"] != y["output_sha"])
        out["different"] += mismatch
        if i in sa and i in sb and sa[i] == sb[i]:
            out["same_timestamp_group"] += 1
            out["different_same_group"] += mismatch
        if not natural:
            count = int(x["batch_id"] in full_a) + int(y["batch_id"] in full_b)
            tag = ("neither_full", "one_full", "both_full")[count]
            out[tag] += 1
            out["different_" + tag] += mismatch
    result = dict(
        requests=len(a),
        different=out["different"],
        control_requests=len(ca),
        control_different=len(ca) - same_control,
        same_timestamp_group=out["same_timestamp_group"],
        different_same_group=out["different_same_group"],
    )
    if not natural:
        for key in ("neither_full", "one_full", "both_full"):
            result[key] = out[key]
            result["different_" + key] = out["different_" + key]
    return result


def analyze(root):
    order = json.loads((root / "order.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    natural = "deltas" in summary
    # Adjacent restarts of the same arm supply a descriptive repeatability check.
    previous = {}
    for index, block in enumerate(order):
        current = {a: read_run(root / k, natural) for a, k in block.items()}
        for base, test in PAIRS:
            ref = block[base]
            run = block[test]
            stats = compare(current[base], current[test])
            if natural:
                n = summary["output_mismatches"][f"{test}_vs_{base}"][index]
            else:
                pair = next(
                    p
                    for p in summary["paired"]
                    if p["baseline"] == ref and p["trial"] == run
                )
                n = pair["results"]["all"]["output_hash_mismatches"]
                require(
                    stats["both_full"] == 2 * pair["results"]["all"]["matched_batches"],
                    "Batch count disagrees",
                )
            require(n == stats["different"], "Mismatch count disagrees")
            yield dict(base=ref, test=run, **stats)
        for arm, last in previous.items():
            yield dict(
                base=order[index - 1][arm],
                test=block[arm],
                **compare(last, current[arm]),
            )
        previous = current


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    rows = list(analyze(opts.root))
    with opts.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
