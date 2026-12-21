import argparse
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean

from analyze import distribution, read_shards, summarize_monitor
from capacity import overlap, queue_intervals
from engine_config import configuration
from long_prefix import DECODE, PAGE, SUFFIX, TIERS
from prefix_summary import LAYER_BYTES, LAYERS, require, verify_pages
from relay_load_summary import request_stats

RELAY_GIBS = {"direct4": 0, "adaptive": 12, "adaptive16": 16}
RELAY_READS_48 = {"direct4": 0, "adaptive": 22, "adaptive16": 26}


def expected_config(name, rank, host):
    bandwidth = RELAY_GIBS[name]
    arm = "four-adaptive" if bandwidth else "four-direct"
    return configuration(host, "B", rank, arm, 0, 700, bandwidth)


def verify_config(name, configs):
    expected = {}
    for rank in range(2):
        config = expected_config(name, rank, "")
        del config["rpc_server_hostname"]
        expected[str(rank)] = config
    require(configs == expected, f"Unexpected {name} receiver configuration")


def full_batches(rows, layers_by_rank):
    confirmed = {}
    for batch_id, members in groupby(rows, key=lambda row: row["batch_id"]):
        batch = list(members)
        tier = batch[0]["target"]
        require(len(batch) == 2 and batch[1]["target"] == tier, "Invalid pair")
        start = min(row["send_ns"] for row in batch)
        end = max(row["end_ns"] for row in batch)
        times = []
        for layers in layers_by_rank:
            spans = layers[bisect_left(layers, [start]) : bisect_left(layers, [end])]
            if len(spans) != LAYERS or any(
                finish > end or size != 2 * tier * LAYER_BYTES or unknown
                for _, finish, size, unknown, *_ in spans
            ):
                break
            times.append(sum(span[1] - span[0] for span in spans) / 1e6)
        if len(times) == 2:
            confirmed[batch_id] = (tier, [row["ttft_ms"] for row in batch], max(times))
    return confirmed


def load_arm(directory):
    proof = json.loads((directory / "evidence.json").read_text())
    window = proof["window"]
    rows = list(read_shards(directory, "requests"))
    samples = list(read_shards(directory, "monitor"))
    groups = json.loads((directory / "groups.json").read_text())
    hardware = summarize_monitor(samples, groups)
    require(
        window["rate"] == 12
        and window["instance"] == "B"
        and window["offered_s"] == 600
        and window["batch_size"] == 2
        and window["workers"] == 64
        and window["rounds"] == 3
        and window["pair_groups"] == 54
        and window["flush_each_batch"]
        and not window["batch_errors"]
        and not window["requests_errors"]
        and len(rows) == window["requests_completed"] == 7200
        and Counter(row["target"] for row in rows) == dict.fromkeys(TIERS, 2400)
        and Counter(row["batch_id"] for row in rows) == dict.fromkeys(range(3600), 2),
        "Incomplete 12 req/s paired replay",
    )
    require(
        proof["unseeded_keys"] == 0
        and set(proof["rank_bytes"]) == {"0", "1"}
        and all(
            rank.get("local_bytes", 0) > 0 and rank.get("remote_bytes", 0) > 0
            for rank in proof["rank_bytes"].values()
        ),
        "Expected only warmed keys and both local and remote reads on each rank",
    )
    require(
        set(proof["ranks"]) == {"0", "1"}
        and all(
            rank["native_range_reads"] == "1"
            and rank["tp_rank"] == rank["gpu_id"] == int(index)
            and rank["visible"] == "2,3,0,1"
            and rank["store_nics"] == "mlx5_4,mlx5_5,mlx5_6,mlx5_7"
            for index, rank in proof["ranks"].items()
        ),
        "Unexpected Store mode, rank or device placement",
    )
    require(
        samples[0]["end_ns"]
        <= window["start_ns"]
        < window["end_ns"]
        <= samples[-1]["ns"]
        and not hardware["unknown_pids"]
        and hardware["gpus_seen"] == 4
        and not hardware["donor_completed_delta"]
        and not hardware["donor_running_max"]
        and not hardware["donor_waiting_max"]
        and samples[-1]["servers"]["B"]["num_requests_total"]
        - samples[0]["servers"]["B"]["num_requests_total"]
        == len(rows),
        "Inconsistent hardware or server activity",
    )
    require(
        all(
            row["first_chunk_tokens"] == 1
            and row["output_tokens"] == DECODE
            and row["finish"]["type"] == "length"
            and row["retractions"] == 0
            and row["prompt_tokens"] == PAGE * row["pages"] + SUFFIX
            and row["cache"]["device"] + row["cache"]["host"]
            == row["cached_tokens"]
            == PAGE * row["pages"]
            for row in rows
        ),
        "Unexpected output or cache coverage",
    )
    by_rank = [list(read_shards(directory, f"layers-{rank}")) for rank in range(2)]
    layers = by_rank[0] + by_rank[1]
    queue = overlap(queue_intervals(rows), layers, proof.get("late_remote"))
    remote = sum(rank["remote_bytes"] for rank in proof["rank_bytes"].values())
    require(
        not queue["unknown_bytes"] and remote == queue["remote_bytes"] > 0,
        "Remote bytes disagree between Store sessions and layer calls",
    )
    pages = Counter(layer[2] // LAYER_BYTES for layer in layers)
    require(all(layer[2] % LAYER_BYTES == 0 for layer in layers), "Partial layer read")
    batches = full_batches(rows, by_rank)
    require(
        {batch[0] for batch in batches.values()} == set(TIERS),
        "Missing confirmed full batches for a target tier",
    )
    return (
        rows,
        batches,
        dict(
            binding_sha256=proof["binding_sha256"],
            requests=request_stats(rows, window),
            scheduled_ttft_ms=distribution(
                row["ttft_ms"]
                + (row["send_ns"] - window["start_ns"]) / 1e6
                - 1000 * row["scheduled_s"]
                for row in rows
            ),
            device_hits=sum(row["cache"]["device"] > 0 for row in rows),
            layer_calls_by_remote_pages=dict(sorted(pages.items())),
            queue_overlap=queue,
            hardware=hardware,
            donor_tx_over_remote=sum(hardware["donor_tx_bytes"]) / remote,
        ),
    )


def compare(baseline, trial, reference="direct", alternative="adaptive"):
    differences = defaultdict(list)
    mismatches = Counter()
    direct_outputs = defaultdict(set)
    trial_outputs = defaultdict(set)
    for direct, adaptive in zip(baseline, trial, strict=True):
        require(
            all(
                direct[field] == adaptive[field]
                for field in (
                    "batch_id",
                    "trace_row",
                    "target",
                    "input_sha",
                    "scheduled_s",
                )
            ),
            "Unmatched input or arrival",
        )
        tier = direct["target"]
        minute = direct["batch_id"] // 360
        differences[tier, minute].append(adaptive["ttft_ms"] - direct["ttft_ms"])
        mismatches[tier] += direct["output_sha"] != adaptive["output_sha"]
        identity = tier, direct["input_sha"]
        direct_outputs[identity].add(direct["output_sha"])
        trial_outputs[identity].add(adaptive["output_sha"])
    results = {}
    for tier in TIERS:
        blocks = [differences[tier, minute] for minute in range(10)]
        inputs = [key for key in direct_outputs if key[0] == tier]
        results[tier] = {
            "mean_paired_ttft_delta_ms": mean(
                value for block in blocks for value in block
            ),
            "minute_mean_delta_ms": [mean(block) for block in blocks],
            "output_hash_mismatches": mismatches[tier],
            f"inputs_with_multiple_{reference}_outputs": sum(
                len(direct_outputs[key]) > 1 for key in inputs
            ),
            f"inputs_with_multiple_{alternative}_outputs": sum(
                len(trial_outputs[key]) > 1 for key in inputs
            ),
            f"inputs_with_new_{alternative}_outputs": sum(
                bool(trial_outputs[key] - direct_outputs[key]) for key in inputs
            ),
        }
    return results


def summarize(root):
    names = ["direct4", "adaptive"]
    if (root / "adaptive16").is_dir():
        names.append("adaptive16")
    verify_pages(root, names, RELAY_READS_48)
    rows, confirmed, result = {}, {}, {}
    for name in names:
        directory = root / name
        verify_config(name, json.loads((directory / "config.json").read_text()))
        rows[name], confirmed[name], result[name] = load_arm(directory)
        require(
            result[name]["binding_sha256"] == result["direct4"]["binding_sha256"],
            "Build mismatch",
        )
        traffic = result[name]["hardware"]["donor_tx_bytes"]
        require(
            traffic == [0, 0]
            if name == "direct4"
            else all(size > 0 for size in traffic),
            f"Unexpected NVLink traffic for {name}",
        )
    comparison = compare(rows["direct4"], rows["adaptive"])
    result["compared_to_direct"] = comparison
    if "adaptive16" in rows:
        for baseline in ("direct", "adaptive"):
            result[f"adaptive16_vs_{baseline}"] = compare(
                rows["direct4" if baseline == "direct" else baseline],
                rows["adaptive16"],
                baseline,
                "adaptive16",
            )
    matched = set.intersection(*(set(batches) for batches in confirmed.values()))
    for tier in TIERS:
        cohort = sorted(
            batch_id
            for batch_id in matched
            if confirmed["direct4"][batch_id][0] == tier
        )
        require(cohort, f"No matched full batches for tier {tier}")
        comparison[tier]["confirmed_full_batches"] = len(cohort)
        for name, batches in confirmed.items():
            comparison[tier][name] = dict(
                ttft_ms=distribution(
                    time for batch_id in cohort for time in batches[batch_id][1]
                ),
                slower_rank_store_ms=distribution(
                    batches[batch_id][2] for batch_id in cohort
                ),
            )
    return result


def plot(summary, destination):
    import matplotlib.pyplot as plt

    figure, (latency, changes) = plt.subplots(
        1, 2, figsize=(10, 3.6), width_ratios=[1, 1.5], layout="constrained"
    )
    sweep = "adaptive16" in summary
    series = [
        ("direct4", "Four-NIC direct", -0.18 if sweep else -0.12, "#476583"),
        (
            "adaptive",
            "Br = 12 GiB/s" if sweep else "Adaptive",
            0 if sweep else 0.12,
            "#008269",
        ),
    ]
    if sweep:
        series.append(("adaptive16", "Br = 16 GiB/s", 0.18, "#b35a23"))
    for arm, label, offset, color in series:
        tiers = summary[arm]["requests"]["by_tier"]
        times = [tiers[str(tier)]["metrics"]["ttft_ms"] for tier in TIERS]
        median = [entry["p50"] for entry in times]
        high = [entry["p95"] - entry["p50"] for entry in times]
        latency.errorbar(
            [index + offset for index in range(len(TIERS))],
            median,
            yerr=([0] * len(high), high),
            color=color,
            fmt="o",
            capsize=5,
            label=label,
        )
    latency.set_xticks(range(len(TIERS)), [str(tier * 2) for tier in TIERS])
    latency.set(
        xlabel="Target remote pages per pair", ylabel="TTFT (ms)", title="Median to P95"
    )
    changes.axhline(0, color="0.45", linewidth=1, linestyle="--")
    comparison = summary["adaptive16_vs_adaptive" if sweep else "compared_to_direct"]
    for tier, color in zip(TIERS, ("#476583", "#b35a23", "#008269"), strict=True):
        means = comparison[tier]["minute_mean_delta_ms"]
        changes.plot(range(1, 11), means, ".-", color=color, label=f"{2 * tier} pages")
    changes.set(
        xticks=range(1, 11),
        xlabel="Scheduled minute",
        ylabel="Mean paired TTFT change (ms)",
        title="Br = 16 minus Br = 12" if sweep else "Adaptive minus direct",
    )
    for axis in (latency, changes):
        axis.grid(axis="y", alpha=0.18)
        if sweep:
            axis.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.22),
                ncol=3,
                columnspacing=0.9,
                handletextpad=0.4,
                frameon=False,
                fontsize=8,
            )
        else:
            axis.legend(frameon=False, fontsize=9)
    figure.savefig(destination, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    summary = summarize(args.root)
    if args.plot:
        plot(summary, args.plot)
    print(json.dumps(summary, indent=2))
