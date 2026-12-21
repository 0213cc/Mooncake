import argparse
import json
from pathlib import Path

from analyze import analyze_run, distribution, read_shards, schedule
from capacity import measure


def paired_counts(first, second):
    if first.keys() != second.keys():
        raise ValueError("Paired request schedules differ")
    if any(
        first[key]["output_tokens"] != second[key]["output_tokens"] for key in first
    ):
        raise ValueError("Paired output lengths differ")
    return dict(
        pairs=len(first),
        matching_hashes=sum(
            first[key]["output_sha"] == second[key]["output_sha"] for key in first
        ),
    )


def summarize(root):
    warm = root / "seed" / "warm"
    warm_rows, warm_stats = analyze_run(warm)
    warmed = schedule(warm_rows)
    idle_samples = [sample["servers"]["B"] for sample in read_shards(warm, "monitor")]
    if (
        warm_stats["errors"]
        or warm_stats["hardware"]["unknown_pids"]
        or any(row["num_running_reqs"] or row["num_queue_reqs"] for row in idle_samples)
        or idle_samples[-1]["num_requests_total"]
        != idle_samples[0]["num_requests_total"]
    ):
        raise ValueError("Warm window has errors or activity on B")
    report = dict(warm_requests=len(warmed), pilot={}, replay={})
    for directory in sorted((root / "pilot").iterdir()):
        report["pilot"][directory.name] = measure(directory)
    baseline = baseline_serial = reference_pages = binding = None
    arms = ["direct4", "relay25", "relay50"]
    if (root / "adaptive").is_dir():
        arms.append("adaptive")
    for arm in arms:
        directory = root / arm / "replay"
        rows, stats = analyze_run(directory)
        requests = schedule(rows)
        paired_counts(warmed, requests)
        hardware = stats["hardware"]
        if (
            hardware["unknown_pids"]
            or hardware["gpus_seen"] != 4
            or hardware["donor_running_max"]
            or hardware["donor_waiting_max"]
            or hardware["donor_completed_delta"]
        ):
            raise ValueError(f"Foreign GPU job or inference on donor in {arm}")
        proof = json.loads((directory / "evidence.json").read_text())
        if any(rank["native_range_reads"] != "1" for rank in proof["ranks"].values()):
            raise ValueError(f"Unexpected Store inputs in {arm}")
        if binding is None:
            binding = proof["binding_sha256"]
        if proof["binding_sha256"] != binding:
            raise ValueError("TENT build differs between arms")
        serial = {
            (row["index"], row["input_sha"]): row
            for row in read_shards(directory, "serial")
        }
        if len(serial) != 32:
            raise ValueError("Serial replay is incomplete")
        checked = [
            json.loads((directory / f"byte-{rank}.json").read_text())
            for rank in range(2)
        ]
        if reference_pages is None:
            reference_pages = checked[0]["page_sha256"]
        if any(
            check["page_sha256"] != reference_pages
            or int(check["destination_gpu"]) != rank + 2
            for rank, check in enumerate(checked)
        ):
            raise ValueError("Content verification inputs or GPUs differ")
        if arm != "direct4" and any(
            f"{rank}->{rank + 2}" not in check.get("relay_admissions", {})
            for rank, check in enumerate(checked)
        ):
            raise ValueError("Sampled GPU bytes did not exercise the requested hops")
        if baseline is None:
            baseline, baseline_serial = requests, serial
        capacity = measure(directory)
        tx = hardware["donor_tx_bytes"]
        if (arm == "direct4" and any(tx)) or (
            arm in ("relay25", "relay50") and not all(tx)
        ):
            raise ValueError(f"Unexpected donor NVLink traffic in {arm}")
        bucket_deltas = []
        for bucket in range(10):
            keys = [key for key in baseline if int(key[-1] // 60) == bucket]
            before = distribution(baseline[key]["ttft_ms"] for key in keys)["p95"]
            after = distribution(requests[key]["ttft_ms"] for key in keys)["p95"]
            bucket_deltas.append(after - before)
        report["replay"][arm] = dict(
            capacity=capacity,
            nvlink_tx_bytes=tx,
            relay_byte_share=sum(tx) / capacity["remote_bytes"],
            nic_rx_bytes={
                name: counters["rx_bytes"] for name, counters in hardware["nic"].items()
            },
            serial_outputs=paired_counts(baseline_serial, serial),
            timed_outputs=paired_counts(baseline, requests),
            within_arm_pairs=stats["within_path_output_comparisons"],
            within_arm_matches=stats["within_path_output_matches"],
            checked_bytes_per_rank=[check["checked_bytes"] for check in checked],
            checked_relay_admissions=[
                check.get("relay_admissions", {}) for check in checked
            ],
            layer_ms_by_rank=proof["layer_ms_by_rank"],
            local_bytes=sum(
                rank.get("local_bytes", 0) for rank in proof["rank_bytes"].values()
            ),
            unseeded_keys=proof["unseeded_keys"],
            remote_bytes_from_unseeded_keys=sum(
                rank.get("remote_bytes_from_unseeded_keys", 0)
                for rank in proof["rank_bytes"].values()
            ),
            minute_p95_delta_ms=bucket_deltas,
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(summarize(parser.parse_args().root), indent=2))
