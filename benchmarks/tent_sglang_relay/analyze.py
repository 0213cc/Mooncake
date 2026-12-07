import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from replay import outcome
from itertools import groupby


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return None

    def quantile(fraction):
        index = (len(ordered) - 1) * fraction
        lower = math.floor(index)
        return ordered[lower] + (ordered[math.ceil(index)] - ordered[lower]) * (
            index - lower
        )

    return dict(
        mean=mean(ordered),
        p50=quantile(0.5),
        p95=quantile(0.95),
        p99=quantile(0.99),
        max=ordered[-1],
    )


def read_shards(directory, prefix):
    paths = sorted(directory.glob(f"{prefix}-*.jsonl.gz"))
    if not paths:
        raise ValueError(f"Missing {prefix} data in {directory}")
    for file in paths:
        with gzip.open(file, "rt") as stream:
            yield from map(json.loads, stream)


def summarize_requests(rows, window):
    if len(rows) != window["requests"] or any(
        row["instance"] != window["instance"] for row in rows
    ):
        raise ValueError("Request ledger and replay window differ")
    successes = [row for row in rows if "error" not in row]
    errors = len(rows) - len(successes)
    if errors != window["errors"] or not successes:
        raise ValueError("Inconsistent completion counts")
    duration = (window["end_ns"] - window["start_ns"]) / 1e9
    limit = window["start_ns"] + window["offered_s"] * 1e9
    body_dispatches = [row for row in rows if "body_sent_ns" in row]
    tokens = sum(row["prompt_tokens"] for row in successes)
    fields = {
        field: distribution(row[field] for row in successes if row[field] is not None)
        for field in ("ttft_ms", "e2e_ms", "tpot_ms", "lag_ms")
    }
    adjacent = []

    def same_request(row):
        return row["index"], row["input_sha"], row["output_tokens"]

    by_input = sorted(
        successes, key=lambda row: (same_request(row), row["scheduled_s"])
    )
    for _, group in groupby(by_input, key=same_request):
        hashes = [row["output_sha"] for row in group]
        adjacent.extend(left == right for left, right in zip(hashes, hashes[1:]))
    return dict(
        **fields,
        requests=len(rows),
        errors=errors,
        completed=len(successes),
        client=window.get("client", "threads"),
        offered_s=window["offered_s"],
        offered_rps=len(rows) / window["offered_s"],
        completed_rps=len(successes) / duration,
        completed_ttft_within_2s=sum(row["ttft_ms"] <= 2000 for row in successes),
        completed_in_window=sum(row["end_ns"] <= limit for row in successes),
        dispatched_in_window=sum(
            row["body_sent_ns"] <= limit for row in body_dispatches
        )
        if body_dispatches
        else None,
        body_lag_ms=distribution(row["body_lag_ms"] for row in body_dispatches),
        timeout_requests=sum(outcome(row) == "timeout" for row in rows),
        empty_stream_requests=sum(outcome(row) == "empty_stream" for row in rows),
        partial_stream_requests=sum(outcome(row) == "partial_stream" for row in rows),
        timeouts_before_first_token=sum(
            row.get("error") == "TimeoutError()" and not row.get("first_chunk_tokens")
            for row in rows
        ),
        multi_token_first_chunks=sum(
            row.get("first_chunk_tokens", 1) > 1 for row in successes
        ),
        drain_s=max(0, duration - window["offered_s"]),
        out_tokens=sum(row["output_tokens"] for row in successes),
        prompt_tokens=tokens,
        within_path_output_comparisons=len(adjacent),
        within_path_output_matches=sum(adjacent),
        queue_ms=distribution(row["queue_s"] * 1000 for row in successes),
        scheduled_ttft_ms=distribution(
            row["ttft_ms"] + row["lag_ms"] for row in successes
        ),
        cache_tokens={
            kind: sum((row["cache"] or {}).get(kind, 0) for row in successes)
            for kind in ("device", "host", "storage")
        },
    )


def summarize_monitor(records, allowed):
    first, last = records[0], records[-1]
    samples = [record["servers"] for record in records]
    unknown = sorted(
        {
            pid
            for record in records
            for _, pid, group in record["apps"]
            if group not in allowed and pid not in allowed
        }
    )
    gpus = {gpu for record in records for gpu, _, _ in record["apps"]}
    counters = {}
    active_nics = [0] * (len(records) - 1)
    for nic in first["nic"]:
        deltas = [
            after["nic"][nic]["PortRcvData"] - before["nic"][nic]["PortRcvData"]
            for before, after in zip(records, records[1:])
        ]
        active_nics = [
            active + int(delta >= 1 << 20) for active, delta in zip(active_nics, deltas)
        ]
        speeds = [
            delta * 1e9 / (after["ns"] - before["ns"]) / 2**30
            for delta, before, after in zip(deltas, records, records[1:])
        ]
        if any(speed < 0 for speed in speeds):
            raise ValueError(f"Non-monotonic ingress counter for {nic}")
        counters[nic] = dict(
            rx_bytes=last["nic"][nic]["PortRcvData"] - first["nic"][nic]["PortRcvData"],
            rx_gib_s=distribution(speeds),
        )
    return dict(
        samples=len(samples),
        any_rail_active_intervals=sum(count > 0 for count in active_nics),
        all_rails_active_intervals=sum(count == len(counters) for count in active_nics),
        **(
            {"both_rails_active_intervals": sum(count == 2 for count in active_nics)}
            if len(counters) == 2
            else {}
        ),
        unknown_pids=unknown,
        gpus_seen=len(gpus),
        nic=counters,
        donor_tx_bytes=[
            end - start for start, end in zip(first["donor_tx"], last["donor_tx"])
        ],
        donor_completed_delta=last["servers"]["A"]["num_requests_total"]
        - first["servers"]["A"]["num_requests_total"],
        donor_running_max=max(point["A"]["num_running_reqs"] for point in samples),
        donor_waiting_max=max(point["A"]["num_queue_reqs"] for point in samples),
        receiver_waiting=distribution(
            point["B"]["num_queue_reqs"] for point in samples
        ),
        receiver_running=distribution(
            point["B"]["num_running_reqs"] for point in samples
        ),
    )


def analyze_run(directory):
    evidence = json.loads((directory / "evidence.json").read_text())
    window = evidence["window"]
    rows = list(read_shards(directory, "requests"))
    result = summarize_requests(rows, window)
    if (directory / "groups.json").exists():
        records = list(read_shards(directory, "monitor"))
        if (
            records[0]["end_ns"] > window["start_ns"]
            or records[-1]["end_ns"] < window["end_ns"]
        ):
            raise ValueError(f"Hardware samples do not bracket {directory}")
        result["hardware"] = summarize_monitor(
            records, json.loads((directory / "groups.json").read_text())
        )
    result["rank_bytes"] = evidence["rank_bytes"]
    result["layer_ms"] = evidence["layer_ms_by_rank"]
    return rows, result


def schedule(rows):
    mapping = {
        (row["cycle"], row["index"], row["input_sha"], row["scheduled_s"]): row
        for row in rows
    }
    if len(mapping) != len(rows):
        raise ValueError("Duplicate scheduled request")
    return mapping


def analyze(directory):
    results = {}
    grouped = {}
    seed_schedule = {}
    for proof in sorted(directory.glob("*/*/evidence.json")):
        arm, label = proof.parent.relative_to(directory).parts
        rows, result = analyze_run(proof.parent)
        results[f"{arm}/{label}"] = result
        if arm == "seed":
            seed_schedule = schedule(rows)
        elif arm in ("single", "dual", "relay", "repeat-single"):
            grouped.setdefault(label, {})[arm] = schedule(rows)
    comparisons = {}
    primary = {}
    seeded_inputs = {(index, digest) for _, index, digest, _ in seed_schedule}
    for label, arms in grouped.items():
        selected = {arm: arm for arm in ("single", "dual", "relay") if arm in arms}
        if label == "mid" and "repeat-single" in arms:
            selected["single"] = "repeat-single"
        primary[label] = {arm: f"{name}/{label}" for arm, name in selected.items()}
        if "single" not in selected:
            continue
        baseline = arms[selected["single"]]
        if {(index, digest) for _, index, digest, _ in baseline} - seeded_inputs:
            raise ValueError(f"{label} contains inputs outside the warmed trace")
        if label == "trace" and baseline.keys() != seed_schedule.keys():
            raise ValueError("Ten-minute replay differs from A's original arrivals")
        for arm, name in selected.items():
            rows = arms[name]
            if rows.keys() != baseline.keys():
                raise ValueError(f"{arm} schedule differs in {label}")
            common = [
                key
                for key in rows
                if "error" not in rows[key] and "error" not in baseline[key]
            ]
            comparisons[f"{label}/{arm}"] = dict(
                paired_requests=len(common),
                final_output_hash_matches=sum(
                    rows[key]["output_sha"] == baseline[key]["output_sha"]
                    for key in common
                ),
            )
    return dict(runs=results, primary=primary, comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory), indent=2))
