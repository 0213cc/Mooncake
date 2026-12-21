"""Describe the two-request timings in an equal-rate SGLang replay."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from analyze import distribution, read_shards
from bandwidth_activity import activity
from bandwidth_arrivals import COUNT, SHAPES, audit
from bandwidth_open import LAYERS, NS, load, records, require
from bandwidth_sessions import rank_sessions
from bandwidth_timeline import attach


def group_of(first, second):
    a, b = first.get("group"), second.get("group")
    i, j = first["index"], second["index"]
    if not a or not b:
        return "partial"
    if a == b == (i, j):
        return "together"
    if a == (i,) and b == (j,):
        return "separate"
    return "other"


def start(row):
    return round(row["forward_entry_s"] * NS)


def first_token(row):
    return row["send_ns"] + round(row["ttft_ms"] * 1e6)


def pairs(rows):
    for x, y in zip(rows[::2], rows[1::2], strict=True):
        require(
            x["index"] % 2 == 0
            and y["index"] == x["index"] + 1
            and x["spacing"] == y["spacing"]
            and x["window"] == y["window"],
            "Unpaired arrivals",
        )
        a, b = sorted((x, y), key=start)
        shape = group_of(x, y)
        entry = start(a)
        diff = start(b) - entry
        item = dict(
            index=x["index"],
            spacing=x["spacing"],
            pages=x["pages"] + y["pages"],
            shape=shape,
            body_ms=abs(x["body_sent_ns"] - y["body_sent_ns"]) / 1e6,
            entry_ms=diff / 1e6,
            token_ms=abs(first_token(x) - first_token(y)) / 1e6,
            tie=diff == 0,
            reversed=start(x) > start(y),
            overlap=diff > 0 and first_token(a) - start(b) > 1_000_000,
            ttft_ms=mean([x["ttft_ms"], y["ttft_ms"]]),
            queue_ms=mean([x["queue_ms"], y["queue_ms"]]),
        )
        if shape == "separate":
            require(diff > 0, "Different Store sessions with a shared entry")
            for prefix, r in (("early", a), ("late", b)):
                end = max(trace[-1] for trace in r["returns"])
                item[prefix + "_start_ms"] = (min(r["starts"]) - entry) / 1e6
                item[prefix + "_end_ms"] = (end - entry) / 1e6
                item[prefix + "_token_ms"] = (first_token(r) - entry) / 1e6
                item[prefix + "_ttft_ms"] = r["ttft_ms"]
            item["between_ms"] = item["late_start_ms"] - item["early_end_ms"]
            item["end_before_first"] = item["late_end_ms"] + 1 < item["early_token_ms"]
        yield item


def by_spacing(path, rows, cases):
    """Count every call once by session membership, even across window edges."""
    calls = defaultdict(lambda: [[], []])
    for rank in (0, 1):
        spans = list(read_shards(path, f"layers-{rank}"))
        ledger = records(path / f"sessions-{rank}.jsonl.gz")
        groups = rank_sessions(rows, cases, ledger, spans)
        if any(not groups.get(i) for i in range(len(rows))):
            return {}
        labels = {g[2]: {rows[j]["spacing"] for j in g[0]} for g in groups.values()}
        require(len(ledger) == len(labels), "Incomplete set of sessions")
        for j in range(0, len(spans), LAYERS):
            tags = labels[spans[j][0]]
            if len(tags) != 1:
                return {}
            calls[next(iter(tags))][rank].extend(spans[j : j + LAYERS])
    window = load(path / "window.json")
    result = {}
    for name, streams in calls.items():
        agg = activity(streams, (window["start_ns"], window["end_ns"]))
        result[name] = dict(
            remote_bytes=agg["rank0_bytes"] + agg["rank1_bytes"],
            either_ns=agg["either_ns"],
            active_gib_s=agg["active_gib_s"],
        )
    return result


def describe(batch):
    values = {
        k: sum(row["shape"] == k for row in batch)
        for k in ("separate", "together", "other", "partial")
    }
    for key in ("tie", "reversed", "overlap"):
        values[key] = sum(r[key] for r in batch)
    for key in ("body_ms", "entry_ms", "token_ms", "ttft_ms", "queue_ms"):
        stats = distribution(r[key] for r in batch)
        for name in ("mean", "p50", "p95"):
            values[key + "_" + name] = stats[name]
    return dict(pairs=len(batch), **values)


def separate_stats(data):
    fields = (
        "early_start_ms",
        "early_end_ms",
        "late_start_ms",
        "late_end_ms",
        "early_token_ms",
        "late_token_ms",
        "early_ttft_ms",
        "late_ttft_ms",
        "entry_ms",
        "between_ms",
    )
    return {
        "matched_pairs": len(data),
        "late_return_before_early_token": sum(r["end_before_first"] for r in data),
        **{k: mean(r[k] for r in data) if data else None for k in fields},
    }


def compare(left, right):
    chosen = [[], []]
    for a, b in zip(left, right, strict=True):
        require(
            all(a[k] == b[k] for k in ("index", "spacing", "pages")),
            "Different planned pair",
        )
        if a["shape"] == b["shape"] == "separate":
            chosen[0].append(a)
            chosen[1].append(b)
    return chosen


def analyze(root):
    cases = load(root / "snapshot/prompts.json")
    arms = load(root / "summary.json")["arms"]
    for i, (block, shape) in enumerate(
        zip(load(root / "order.json"), SHAPES, strict=True), 1
    ):
        require(len(block) == 2 and "direct" in block, "Expected a direct comparison")
        observed = {}
        rates = {}
        for name in block.values():
            path = root / name
            rows = audit(list(read_shards(path, "requests")), cases, shape)
            attach(path, cases, rows)
            rates[name] = by_spacing(path, rows, cases)
            observed[name] = list(pairs(rows))
        for label in ("U", "P"):
            batches = [
                [r for r in observed[name] if r["spacing"] == label]
                for name in block.values()
            ]
            matched = compare(*batches)
            for (arm, name), batch, selected in zip(
                block.items(), batches, matched, strict=True
            ):
                stats = describe(batch)
                ref = arms[name]["summary"][label]
                rate = rates[name].get(label)
                require(
                    len(batch) == COUNT
                    and 2 * stats["together"] == ref["intended_pair"]
                    and abs(stats["ttft_ms_mean"] - ref["ttft_ms"]["mean"]) < 1e-7
                    and abs(stats["queue_ms_mean"] - ref["queue_ms"]["mean"]) < 1e-7
                    and (not rate or rate["remote_bytes"] == ref["remote_bytes"]),
                    "Timing, membership or volume mismatch",
                )
                yield dict(
                    block=i,
                    run=name,
                    arm=arm,
                    spacing=label,
                    **stats,
                    remote_bytes=ref["remote_bytes"],
                    either_ns=rate["either_ns"] if rate else None,
                    active_gib_s=rate["active_gib_s"] if rate else None,
                    **separate_stats(selected),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = list(analyze(args.root))
    with args.output.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)
