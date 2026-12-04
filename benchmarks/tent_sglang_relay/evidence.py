import argparse
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def ledger(directory):
    records = []
    ranks = {}
    for log in sorted(directory.glob("reads-*.jsonl")):
        with log.open() as stream:
            ranks[log.stem] = json.loads(next(stream))
            records.extend((log.stem, json.loads(line)) for line in stream)
    if len(ranks) != 4:
        raise ValueError(f"Expected four serving ranks, got {ranks}")
    return ranks, records


def inspect(holder, records):
    keys = sorted({key for _, record in records for key in record["bytes"]})
    pending = holder / "inspect.tmp"
    request = holder / "inspect.json"
    pending.write_text(json.dumps(keys))
    pending.replace(request)
    deadline = time.monotonic() + 90
    while request.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out reading replica descriptors from the Store")
        time.sleep(0.25)
    placements = json.loads((holder / "placements.json").read_text())
    if set(placements) != set(keys):
        raise ValueError("The Store replica manifest does not cover the read sessions")
    return placements


def admissions(directory):
    pattern = re.compile(
        r"I(\d{8} \d\d:\d\d:\d\d\.\d+) .*?GPU read relay: RDMA -> cuda:1 -> NVLink -> cuda:0, bytes=(\d+)"
    )
    for worker in ("A", "B"):
        with (directory / f"{worker}.log").open(errors="replace") as stream:
            for line in stream:
                matched = pattern.search(line)
                if matched:
                    timestamp = datetime.strptime(
                        matched[1], "%Y%m%d %H:%M:%S.%f"
                    ).replace(tzinfo=timezone.utc)
                    yield worker, int(timestamp.timestamp() * 1e9), int(matched[2])


def collect(directory, holder, remote_ip, experiment):
    ranks, records = ledger(directory)
    placements = inspect(holder, records)
    routes = list(admissions(directory))
    result = {"ranks": ranks, "phases": {}}
    for phase in ("seed", "repeat"):
        window = json.loads((directory / f"{experiment}-{phase}.json").read_text())
        counts = Counter()
        by_rank = {}
        remote_bins = Counter()
        for rank, record in records:
            if window["start_ns"] <= record["ns"] <= window["end_ns"]:
                totals = by_rank.setdefault(rank, Counter())
                for key, size in record["bytes"].items():
                    host = placements[key][0].rsplit(":", 1)[0]
                    field = "remote_bytes" if host == remote_ip else "local_bytes"
                    counts[field] += size
                    totals[field] += size
                    if field == "remote_bytes":
                        second = (record["ns"] - window["start_ns"]) // 1_000_000_000
                        remote_bins[second] += size
        sizes = Counter()
        for worker, timestamp, size in routes:
            if window["start_ns"] <= timestamp <= window["end_ns"]:
                counts["relay_bytes"] += size
                counts["relay_admissions"] += 1
                by_rank.setdefault("reads-" + worker + "-0", Counter())[
                    "relay_bytes"
                ] += size
                sizes[size] += 1
        if counts["relay_bytes"] > counts["remote_bytes"]:
            raise ValueError(f"Unreconciled relay and rank read counters: {counts}")
        result["phases"][phase] = dict(
            window=window,
            totals=counts,
            ranks=by_rank,
            relay_sizes=sizes,
            remote_completed_bytes_by_second=remote_bins,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("holder", type=Path)
    parser.add_argument("remote_ip")
    parser.add_argument("experiment", choices=("formal", "smoke"))
    args = parser.parse_args()
    collect(args.directory, args.holder, args.remote_ip, args.experiment)
