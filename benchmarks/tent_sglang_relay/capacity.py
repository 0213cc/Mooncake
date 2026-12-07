import argparse
import json
from bisect import bisect_left, bisect_right
from pathlib import Path

from analyze import read_shards, summarize_requests


def queue_intervals(rows):
    intervals = []
    for row in rows:
        if "error" in row or row["retractions"] != 0 or row["forward_entry_s"] is None:
            raise ValueError("Need complete queue timings without retractions")
        end = round(row["forward_entry_s"] * 1e9)
        start = end - round(row["queue_s"] * 1e9)
        if not row["send_ns"] - 1_000_000 <= start <= end <= row["end_ns"] + 1_000_000:
            raise ValueError("Server queue interval outside client request lifetime")
        if start < end:
            intervals.append((start, end))
    merged = []
    for start, end in sorted(intervals):
        if merged and merged[-1][1] >= start:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def overlap(intervals, reads, late_remote=None):
    starts = [start for start, _ in intervals]
    ends = [end for _, end in intervals]
    total = full = partial = at_end = unknown = operations = 0
    overlapping_calls = completing_calls = 0
    for start, end, size, unplaced, *details in reads:
        if details:
            for key, count in details[0].items():
                if key in (late_remote or {}):
                    size += count if late_remote[key] else 0
                    unplaced -= count
        unknown += unplaced
        if not size:
            continue
        total += size
        operations += 1
        index = bisect_right(ends, start)
        if index < len(starts) and starts[index] < end:
            partial += size
            overlapping_calls += 1
            if starts[index] <= start and ends[index] >= end:
                full += size
        index = bisect_left(ends, end)
        if index < len(starts) and starts[index] <= end:
            at_end += size
            completing_calls += 1
    return dict(
        remote_bytes=total,
        unknown_bytes=unknown,
        remote_calls=operations,
        calls_overlapping_queue=overlapping_calls,
        calls_completing_while_queued=completing_calls,
        fully_overlapping_bytes=full,
        possibly_overlapping_bytes=partial,
        bytes_completing_while_queued=at_end,
    )


def lines(file):
    with file.open() as stream:
        yield from map(json.loads, stream)


def measure(directory, label=None):
    proof = f"{label}-evidence.json" if label else "evidence.json"
    evidence = json.loads((directory / proof).read_text())
    window = evidence["window"]
    rows = list(
        lines(directory / f"{label}.jsonl")
        if label
        else read_shards(directory, "requests")
    )
    stats = summarize_requests(rows, window)
    intervals = queue_intervals(rows)
    reads = (
        (
            row
            for rank in range(2)
            for row in lines(directory / f"layers-{rank}.jsonl")
            if window["start_ns"] <= row[0] <= row[1] <= window["end_ns"]
        )
        if label
        else read_shards(directory, "layers")
    )
    counts = overlap(intervals, reads, evidence.get("late_remote"))
    reference = sum(
        rank.get("remote_bytes", 0) for rank in evidence["rank_bytes"].values()
    )
    if counts["unknown_bytes"] or not reference or counts["remote_bytes"] != reference:
        raise ValueError(
            f"Layer reads and independently resolved Store bytes differ: {counts}, {reference}"
        )
    return dict(
        target_rps=window["rate"],
        completed=stats["completed"],
        requests=stats["requests"],
        completed_rps=stats["completed_rps"],
        ttft_ms=stats["ttft_ms"],
        queue_ms=stats["queue_ms"],
        e2e_ms=stats["e2e_ms"],
        tpot_ms=stats["tpot_ms"],
        body_lag_ms=stats["body_lag_ms"],
        queue_wall_s=sum(end - start for start, end in intervals) / 1e9,
        **counts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("label", nargs="?")
    args = parser.parse_args()
    print(json.dumps(measure(args.directory, args.label), indent=2))
