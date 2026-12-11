import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from long_prefix import batch_request, candidates, item_for, schedule


def flush_cache(port):
    request = Request(
        f"http://127.0.0.1:{port}/flush_cache?timeout=30", method="POST"
    )
    with urlopen(request, timeout=45) as response:
        if response.status != 200:
            raise RuntimeError(f"Cache flush returned HTTP {response.status}")
        response.read()


def run_pairs(args):
    root = args.root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    branches = candidates(root / "conversation_trace.jsonl")
    cases = json.loads((root / "seed/cases.json").read_text())
    groups = schedule(cases, paired=True, rounds=args.rounds)
    if not groups or any(len(members) != 2 for _, members in groups):
        raise RuntimeError("The fixed pair schedule is incomplete")

    interval = 2.0 / args.rate
    origin = time.monotonic()
    start_ns = time.time_ns()
    offered_end = origin + args.seconds
    offered_end_ns = start_ns + int(args.seconds * 1e9)
    records = []
    flush_times = []
    batch_events = []
    batch_id = 0

    def submit_batch(number, due):
        repeat, members = groups[number % len(groups)]
        cycle = number // len(groups)
        flush_ms = None
        if args.flush_each_batch:
            flush_started = time.monotonic()
            flush_cache(args.port)
            flush_ms = (time.monotonic() - flush_started) * 1000
            flush_times.append(flush_ms)
        items = [
            item_for(
                branches,
                case,
                batch_id=number,
                cycle=cycle,
                pair_group=number % len(groups),
                repeat=repeat,
                scheduled_s=due - origin,
                flush_ms=flush_ms,
            )
            for case in members
        ]
        dispatch_s = time.monotonic() - origin
        future = executor.submit(batch_request, args.port, items)
        records.append((number, due, dispatch_s, future))
        batch_events.append(
            {
                "batch_id": number,
                "cycle": cycle,
                "pair_group": number % len(groups),
                "repeat": repeat,
                "scheduled_s": due - origin,
                "dispatch_s": dispatch_s,
                "dispatch_lag_ms": (dispatch_s - (due - origin)) * 1000,
                "flush_ms": flush_ms,
            }
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        while True:
            due = origin + batch_id * interval
            if due >= offered_end:
                break
            time.sleep(max(0, due - time.monotonic()))
            submit_batch(batch_id, due)
            batch_id += 1

        rows = []
        errors = []
        for number, due, dispatch_s, future in records:
            event = batch_events[number]
            try:
                batch_rows = future.result()
                rows.extend(batch_rows)
                event.update(
                    requests_completed=len(batch_rows),
                    send_ns=min(row["send_ns"] for row in batch_rows),
                    end_ns=max(row["end_ns"] for row in batch_rows),
                )
            except Exception as error:
                errors.append(
                    {
                        "batch_id": number,
                        "scheduled_s": due - origin,
                        "dispatch_s": dispatch_s,
                        "error": repr(error),
                    }
                )
                event.update(requests_completed=0, error=repr(error))

    time.sleep(max(0, offered_end - time.monotonic()))

    rows.sort(key=lambda row: (row.get("batch_id", -1), row.get("trace_row", -1)))
    (output / "pairs.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    )
    (output / "errors.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in errors)
    )
    (output / "batches.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in batch_events)
    )

    end_ns = time.time_ns()
    flush_summary = {}
    if flush_times:
        flush_summary = {
            "p50_ms": statistics.median(flush_times),
            "max_ms": max(flush_times),
        }
    window = {
        "phase": "pairs-load",
        "instance": args.instance,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "offered_s": args.seconds,
        "rate": args.rate,
        "rate_req_s": args.rate,
        "batch_size": 2,
        "batch_rate_s": args.rate / 2,
        "batches_expected": batch_id,
        "requests_expected": batch_id * 2,
        "requests_completed": len(rows),
        "batch_errors": len(errors),
        "requests_errors": batch_id * 2 - len(rows),
        "pair_groups": len(groups),
        "rounds": args.rounds,
        "workers": args.workers,
        "flush_each_batch": args.flush_each_batch,
        "drain_s": max(0, (end_ns - offered_end_ns) / 1e9),
        "flush": flush_summary,
    }
    lags = [event["dispatch_lag_ms"] for event in batch_events]
    if lags:
        flush_summary["dispatch_lag_p50_ms"] = statistics.median(lags)
        flush_summary["dispatch_lag_max_ms"] = max(lags)
    (output / "pairs-window.json").write_text(json.dumps(window, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pairs", choices=("pairs",))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--rate", type=float, default=12)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--instance", choices=("A", "B"), default="B")
    parser.add_argument(
        "--flush-each-batch",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    arguments = parser.parse_args()
    run_pairs(arguments)
