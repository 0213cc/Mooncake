"""Audit SGLang prefill counts and first-token timing against both Store traces."""

import argparse
import csv
import gzip
import json
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import mean

from bandwidth_open import PAGE, SERIAL, SIZES, SUFFIX, buckets
from bandwidth_sessions import read
from prefix_archive import load
from prefix_summary import records, require

PREFILL = re.compile(
    rb"TP0\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), "
    rb".*?#running-req: (\d+), #queue-req: (\d+), #pending-token: (\d+)"
)
# A margin for comparing client timestamps with same-host Store timestamps.
MARGIN = 1_000_000


def extract(lines):
    """Keep only six integer counters per batch. Drop server and client details."""
    data = []
    overlap = limit = False
    for entry in lines:
        overlap |= b"'disable_overlap_schedule': False" in entry
        limit |= b"max_total_num_tokens=65536," in entry
        if b"TP0] Prefill batch" in entry:
            match = PREFILL.search(entry)
            require(match is not None, "Unrecognized prefill format")
            data.append(list(map(int, match.groups())))
    require(overlap and limit, "Expected overlap scheduling and 65,536 token pool")
    require([v[:3] for v in data[:2]] == [[1, 7, 0], [1, 1, 0]], "Unexpected setup")
    require(
        [v[:3] for v in data[-SERIAL:]]
        == [[1, SUFFIX, n * PAGE] for n in SIZES[:SERIAL]],
        "Unrecognized serial control",
    )
    measured = data[2:-SERIAL]
    require(sum(v[0] for v in measured) == 5760, "Unexpected measured prefill count")
    return measured


def pack(folder, dest):
    with (folder / "B.log").open("rb") as stream:
        rows = extract(stream)
    encoded = b"".join((json.dumps(v) + "\n").encode() for v in rows)
    dest.write_bytes(gzip.compress(encoded, mtime=0))


def annotate(rows, prefill):
    """Use ordered, complete sessions only. Check counts before joining by position."""
    require(all(r["group"] for r in rows), "Partial, missing or split session")
    groups = sorted({r["group"] for r in rows}, key=lambda g: rows[g[0]]["begin_ns"])
    require(
        len(groups) == len(prefill)
        and Counter(i for g in groups for i in g) == Counter(range(len(rows))),
        "Session partition disagrees with requests or prefill count",
    )
    for i, (group, counts) in enumerate(zip(groups, prefill, strict=True)):
        new, tokens, cached, running, waiting, pending = counts
        current = rows[group[0]]
        require(
            new == len(group)
            and tokens == SUFFIX * new
            and cached == PAGE * sum(rows[j]["pages"] for j in group)
            and all(
                rows[j]["group"] == group
                and rows[j]["forward_entry_s"] == current["forward_entry_s"]
                for j in group
            ),
            "Inconsistent prefill and Store members",
        )
        if i:
            previous = rows[groups[i - 1][0]]
            require(
                previous["forward_entry_s"] < current["forward_entry_s"]
                and previous["finish_ns"] <= current["begin_ns"],
                "Unexpected order or overlapping Store sessions",
            )
        for j in group:
            r = rows[j]
            entry = round(r["forward_entry_s"] * 1e9)
            # The HTTP metadata comes from TP0. TP1 may already be
            # fetching its first layer when TP0 records forward entry.
            require(
                r["send_ns"] - MARGIN <= entry <= r["rank0_begin_ns"] + MARGIN
                and r["first_ns"] + MARGIN >= r["finish_ns"]
                and r["end_ns"] + MARGIN >= r["first_ns"],
                "Incompatible client and server timing",
            )
            r.update(
                running=running,
                waiting=waiting,
                pending=pending,
                entry_ns=entry,
                next_started=False,
                next_ended=False,
                next_before_end=False,
                next_entry_ms=None,
            )
    for g, h in pairwise(groups):
        following = rows[h[0]]
        for j in g:
            r = rows[j]
            # Later calls may belong to the same request stream in both arms.
            # Compare distinct prefill sessions, never two members of one batch.
            r["next_started"] = following["begin_ns"] + MARGIN < r["first_ns"]
            r["next_ended"] = following["finish_ns"] + MARGIN < r["first_ns"]
            r["next_before_end"] = following["entry_ns"] < r["end_ns"] + MARGIN
            # Use adjacent singletons inside a single constant-rate window.
            if (
                r["window"] == following["window"]
                and len(g) == len(h) == 1
                and min(r["queue_ms"], following["queue_ms"]) >= 100
            ):
                r["next_entry_ms"] = (following["entry_ns"] - r["entry_ns"]) / 1e6


def idle(r):
    return not r["running"] and not r["next_before_end"]


def stats(data):
    """Request-weighted diagnostics, including the two members of a joint read."""
    ended = [r for r in data if r["next_ended"]]
    rest = [r for r in data if not r["next_ended"]]
    steps = [r["next_entry_ms"] for r in data if r["next_entry_ms"] is not None]
    return dict(
        requests=len(data),
        joint=sum(len(r["group"]) > 1 for r in data),
        existing=sum(r["running"] > 0 for r in data),
        next_started=sum(r["next_started"] for r in data),
        next_ended=len(ended),
        isolated=sum(idle(r) and len(r["group"]) == 1 for r in data),
        queued_steps=len(steps),
        entry_interval_ms=mean(steps) if steps else None,
        after_next_ms=mean(r["after_ms"] for r in ended) if ended else None,
        after_rest_ms=mean(r["after_ms"] for r in rest) if rest else None,
        **{
            key: mean(r[key] for r in data)
            for key in (
                "ttft_ms",
                "queue_ms",
                "before_ms",
                "store_ms",
                "gap_ms",
                "after_ms",
            )
        },
    )


def compare(a, b):
    require(
        len(a) == len(b)
        and all(
            x["input_sha"] == y["input_sha"] and x["index"] == y["index"]
            for x, y in zip(a, b, strict=True)
        ),
        "Not the same arrivals",
    )
    counts = Counter()
    for x, y in zip(a, b, strict=True):
        if x["group"] != y["group"]:
            group = "changed_group"
        elif len(x["group"]) == 1 and idle(x) and idle(y):
            group = "isolated"
        elif (x["running"], x["next_before_end"]) == (
            y["running"],
            y["next_before_end"],
        ):
            group = "same_context"
        else:
            group = "changed_context"
        counts[group] += 1
        counts["different_" + group] += x["output_sha"] != y["output_sha"]
    return {
        name: counts[name]
        for k in ("changed_group", "isolated", "same_context", "changed_context")
        for name in (k, "different_" + k)
    }


def analyze(root):
    cases = load(root / "snapshot/prompts.json")
    summary = load(root / "summary.json")
    runs, pairs, previous = [], [], {}
    for block in load(root / "order.json"):
        data = {}
        for arm, name in block.items():
            rows = read(root / name, cases)
            annotate(rows, records(root / name / "prefill.jsonl.gz"))
            for cohort, selection in buckets(rows):
                values = stats(selection)
                ref = summary["arms"][name]["summary"][cohort]
                require(
                    abs(ref["ttft_ms"]["mean"] - values["ttft_ms"]) < 1e-7
                    and abs(
                        values["ttft_ms"]
                        - sum(
                            values[k + "_ms"]
                            for k in ("queue", "before", "store", "gap", "after")
                        )
                    )
                    < 1e-7,
                    "Time totals do not agree",
                )
                runs.append(dict(run=name, arm=arm, cohort=cohort, **values))
            if arm in previous:
                base, earlier = previous[arm]
                pairs.append(dict(base=base, test=name, **compare(earlier, rows)))
            previous[arm] = (name, rows)
            data[arm] = rows
        for key in summary["deltas"]:
            test, base = key.split("_vs_")
            pairs.append(
                dict(
                    base=block[base],
                    test=block[test],
                    **compare(data[base], data[test]),
                )
            )
    return runs, pairs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument(
        "--pack", action="store_true", help="Extract one completed server log"
    )
    args = cli.parse_args()
    if args.pack:
        pack(args.root, args.dest)
        return
    for name, rows in zip(("prefill", "context"), analyze(args.root), strict=True):
        with (args.dest / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
