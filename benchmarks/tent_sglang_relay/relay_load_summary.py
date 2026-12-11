import argparse
import gzip
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


PATHS = ("direct4", "relay25", "relay50")
STATES = ("idle", "loaded")
TIERS = (8, 16, 24)
FIELDS = ("ttft_ms", "e2e_ms", "tpot_ms", "queue_ms", "lag_ms", "flush_ms")


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return None
    return {
        "mean": mean(values),
        "p50": quantile(values, 0.5),
        "p95": quantile(values, 0.95),
        "p99": quantile(values, 0.99),
        "max": max(values),
    }


def read_jsonl(path):
    source = path if path.exists() else path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_window(directory, instance):
    path = directory / "pairs-window.json"
    if instance == "A":
        path = directory / "background" / "pairs-window.json"
    return json.loads(path.read_text())


def load_requests(directory, instance):
    path = directory / "pairs.jsonl"
    if instance == "A":
        path = directory / "background" / "pairs.jsonl"
    return read_jsonl(path)


def field_value(row, field):
    if field == "queue_ms":
        value = row.get("queue_s")
        return None if value is None else value * 1000
    return row.get(field)


def request_stats(rows, window):
    completed = [row for row in rows if "error" not in row]
    stats = {
        "requests": len(rows),
        "completed": len(completed),
        "errors": len(rows) - len(completed),
        "offered_rps": len(rows) / window["offered_s"],
        "completed_rps": len(completed)
        / ((window["end_ns"] - window["start_ns"]) / 1e9),
        "metrics": {
            field: distribution(field_value(row, field) for row in completed)
            for field in FIELDS
        },
        "by_tier": {},
    }
    for tier in TIERS:
        cohort = [row for row in completed if row["target"] == tier]
        stats["by_tier"][str(tier)] = {
            "requests": len(cohort),
            "batches": len({row["batch_id"] for row in cohort}),
            "metrics": {
                field: distribution(field_value(row, field) for row in cohort)
                for field in FIELDS
            },
        }
    return stats


def paired_deltas(baseline, alternative):
    base_map = {
        (row["batch_id"], row["trace_row"]): row
        for row in baseline
        if "error" not in row
    }
    trial_map = {
        (row["batch_id"], row["trace_row"]): row
        for row in alternative
        if "error" not in row
    }
    if base_map.keys() != trial_map.keys():
        raise ValueError("Compared windows have different successful schedules")

    result = {}
    for tier in TIERS:
        keys = [key for key in sorted(base_map) if base_map[key]["target"] == tier]
        metrics = {}
        for field in FIELDS:
            by_batch = defaultdict(list)
            for key in keys:
                left = field_value(base_map[key], field)
                right = field_value(trial_map[key], field)
                if left is not None and right is not None:
                    by_batch[key[0]].append(right - left)
            cluster_means = [mean(values) for _, values in sorted(by_batch.items())]
            if not cluster_means:
                continue
            rng = random.Random(27183 + tier + len(field))
            bootstrap = sorted(
                mean(rng.choices(cluster_means, k=len(cluster_means)))
                for _ in range(10000)
            )
            metrics[field] = {
                "mean_delta": mean(cluster_means),
                "p50_delta": quantile(cluster_means, 0.5),
                "p95_delta": quantile(cluster_means, 0.95),
                "bootstrap_95": [bootstrap[249], bootstrap[9749]],
                "clusters": len(cluster_means),
            }
        result[str(tier)] = {
            "requests": len(keys),
            "batches": len({key[0] for key in keys}),
            "metrics": metrics,
            "output_hash_mismatches": sum(
                base_map[key].get("output_sha") != trial_map[key].get("output_sha")
                for key in keys
            ),
        }
    return result


def interpolate(records, timestamp, getter):
    records = sorted(records, key=lambda row: row["ns"])
    if timestamp <= records[0]["ns"]:
        return float(getter(records[0]))
    if timestamp >= records[-1]["ns"]:
        return float(getter(records[-1]))
    for left, right in zip(records, records[1:]):
        if left["ns"] <= timestamp <= right["ns"]:
            fraction = (timestamp - left["ns"]) / (right["ns"] - left["ns"])
            return float(getter(left)) + fraction * (
                float(getter(right)) - float(getter(left))
            )
    raise AssertionError(timestamp)


def monitor_stats(directory, window):
    records = read_jsonl(directory / "formal-monitor.jsonl")
    start, end = window["start_ns"], window["end_ns"]
    nics = sorted(records[0]["nic"])

    def delta(getter):
        return interpolate(records, end, getter) - interpolate(records, start, getter)

    nic_rx = {
        nic: delta(
            lambda row, nic=nic: row["nic"][nic]["PortRcvData"]
        )
        for nic in nics
    }
    nic_tx = {
        nic: delta(
            lambda row, nic=nic: row["nic"][nic]["PortXmitData"]
        )
        for nic in nics
    }
    donor_tx = [
        delta(lambda row, index=index: row["donor_tx"][index])
        for index in (0, 1)
    ]
    in_window = [row for row in records if start <= row["ns"] <= end]
    return {
        "samples": len(records),
        "window_covered": records[0]["ns"] <= start
        and records[-1]["end_ns"] >= end,
        "sample_range_ns": [records[0]["ns"], records[-1]["end_ns"]],
        "nic_rx_bytes": nic_rx,
        "nic_tx_bytes": nic_tx,
        "nic_rx_gib": {nic: value / 2**30 for nic, value in nic_rx.items()},
        "donor_tx_bytes": donor_tx,
        "donor_tx_gib": [value / 2**30 for value in donor_tx],
        "server_request_counter_delta": {
            name: delta(
                lambda row, name=name: row["servers"][name]["num_requests_total"]
            )
            for name in ("A", "B")
        },
        "server_queue_max": {
            name: max(row["servers"][name]["num_queue_reqs"] for row in in_window)
            for name in ("A", "B")
        },
    }


def store_stats(directory, window, placements, storage_host):
    ranks = {}
    for rank in (0, 1):
        sessions = read_jsonl(directory / f"reads-B-{rank}.jsonl")[1:]
        layers = read_jsonl(directory / f"layers-{rank}.jsonl")
        sessions = [
            row
            for row in sessions
            if window["start_ns"] <= row["ns"] <= window["end_ns"]
        ]
        layers = [
            row
            for row in layers
            if window["start_ns"] <= row[0] <= row[1] <= window["end_ns"]
        ]
        ranks[str(rank)] = {
            "sessions": len(sessions),
            "layers": len(layers),
            "session_bytes": sum(sum(row["bytes"].values()) for row in sessions),
            "session_remote_bytes": sum(
                size
                for row in sessions
                for key, size in row["bytes"].items()
                if placements[key][0].rsplit(":", 1)[0] == storage_host
            ),
            "layer_remote_bytes": sum(row[2] for row in layers),
            "layer_ms": sum(row[1] - row[0] for row in layers) / 1e6,
        }
    remote_bytes = sum(row["layer_remote_bytes"] for row in ranks.values())
    session_bytes = sum(row["session_remote_bytes"] for row in ranks.values())
    return {
        "ranks": ranks,
        "sessions": sum(row["sessions"] for row in ranks.values()),
        "layers": sum(row["layers"] for row in ranks.values()),
        "remote_bytes": remote_bytes,
        "remote_bytes_from_sessions": session_bytes,
        "session_layer_bytes_match": remote_bytes == session_bytes,
    }


def hardware_stats(directory, window, placements, storage_host):
    store = store_stats(directory, window, placements, storage_host)
    monitor = monitor_stats(directory, window)
    remote_bytes = store["remote_bytes"]
    monitor["donor_tx_over_remote"] = (
        sum(monitor["donor_tx_bytes"]) / remote_bytes if remote_bytes else None
    )
    return {"store": store, "monitor": monitor}


def build_summary(root, storage_host, suffix="r1"):
    placements = json.loads(
        (root / "holder" / "warmed-placement.json").read_text()
    )
    windows = {}
    rows = {}
    for path in PATHS:
        for state in STATES:
            label = f"{path}-{state}"
            directory = root / f"{label}-{suffix}"
            b_window = load_window(directory, "B")
            b_rows = load_requests(directory, "B")
            windows[label] = {
                "directory": str(directory),
                "B_window": b_window,
                "B": request_stats(b_rows, b_window),
                "B_hardware": hardware_stats(
                    directory, b_window, placements, storage_host
                ),
            }
            rows[(label, "B")] = b_rows
            if state == "loaded":
                a_window = load_window(directory, "A")
                a_rows = load_requests(directory, "A")
                windows[label]["A_window"] = a_window
                windows[label]["A"] = request_stats(a_rows, a_window)
                rows[(label, "A")] = a_rows

    comparisons = {
        "B_loaded_minus_idle": {
            path: paired_deltas(
                rows[(f"{path}-idle", "B")], rows[(f"{path}-loaded", "B")]
            )
            for path in PATHS
        },
        "A_loaded_relay_minus_direct": {
            path: paired_deltas(
                rows[("direct4-loaded", "A")], rows[(f"{path}-loaded", "A")]
            )
            for path in ("relay25", "relay50")
        },
    }
    hardware_deltas = {}
    for path in PATHS:
        idle = windows[f"{path}-idle"]["B_hardware"]
        loaded = windows[f"{path}-loaded"]["B_hardware"]
        hardware_deltas[path] = {
            "remote_bytes_delta": loaded["store"]["remote_bytes"]
            - idle["store"]["remote_bytes"],
            "nic_rx_delta_bytes": {
                nic: loaded["monitor"]["nic_rx_bytes"][nic]
                - idle["monitor"]["nic_rx_bytes"][nic]
                for nic in loaded["monitor"]["nic_rx_bytes"]
            },
            "donor_tx_delta_bytes": [
                loaded["monitor"]["donor_tx_bytes"][index]
                - idle["monitor"]["donor_tx_bytes"][index]
                for index in (0, 1)
            ],
            "donor_tx_ratio_delta": loaded["monitor"]["donor_tx_over_remote"]
            - idle["monitor"]["donor_tx_over_remote"],
        }
    relay_hardware = {}
    for state in STATES:
        direct = windows[f"direct4-{state}"]["B_hardware"]
        relay_hardware[state] = {}
        for path in ("relay25", "relay50"):
            relay = windows[f"{path}-{state}"]["B_hardware"]
            relay_hardware[state][path] = {
                "nic_rx_delta_bytes": {
                    nic: relay["monitor"]["nic_rx_bytes"][nic]
                    - direct["monitor"]["nic_rx_bytes"][nic]
                    for nic in relay["monitor"]["nic_rx_bytes"]
                },
                "donor_tx_delta_bytes": [
                    relay["monitor"]["donor_tx_bytes"][index]
                    - direct["monitor"]["donor_tx_bytes"][index]
                    for index in (0, 1)
                ],
                "donor_tx_ratio_delta": relay["monitor"]["donor_tx_over_remote"]
                - direct["monitor"]["donor_tx_over_remote"],
            }
    return {
        "experiment": {
            "paths": list(PATHS),
            "states": list(STATES),
            "rate_req_s": 12,
            "batch_size": 2,
            "offered_seconds": 600,
            "rounds": 3,
        },
        "windows": windows,
        "comparisons": comparisons,
        "hardware_deltas_loaded_minus_idle": hardware_deltas,
        "hardware_deltas_relay_minus_direct": relay_hardware,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--storage-host", default="10.233.114.196")
    parser.add_argument("--suffix", default="r1")
    args = parser.parse_args()
    result = json.dumps(
        build_summary(args.root, args.storage_host, args.suffix), indent=2
    ) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")
