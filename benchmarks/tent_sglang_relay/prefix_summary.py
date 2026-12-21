import argparse
import gzip
import json
import random
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean

from analyze import distribution
from capacity import overlap, queue_intervals
from long_prefix import DECODE, PAGE, SUFFIX, TIERS


LAYER_BYTES = 589824
LAYERS = 27
PAGE_BYTES = LAYERS * LAYER_BYTES


def records(file):
    with gzip.open(file, "rt") as stream:
        return list(map(json.loads, stream))


def require(value, message):
    if not value:
        raise ValueError(message)


def audit_batch(sessions, layers, members, remote):
    require(len(layers) == LAYERS * len(sessions), "Layer/session count disagreement")
    keys = set.union(*members)
    require(
        set().union(*(set(row["bytes"]) for row in sessions)) == keys,
        "Page identities disagree with input",
    )
    totals = Counter()
    for session in sessions:
        totals.update(session["bytes"])
    require(
        all(
            totals[key] <= PAGE_BYTES * sum(key in member for member in members)
            for key in keys
        ),
        "Page was loaded more often than requested",
    )
    both = False
    for index, session in enumerate(sessions):
        sizes = session["bytes"]
        for key, size in sizes.items():
            require(
                0 < size <= PAGE_BYTES * sum(key in member for member in members)
                and size % PAGE_BYTES == 0,
                "Partial or duplicate page",
            )
        count = sum(size for key, size in sizes.items() if remote[key]) // PAGE_BYTES
        calls = layers[LAYERS * index : LAYERS * (index + 1)]
        if index:
            require(
                sessions[index - 1]["ns"] <= calls[0][0], "Interleaved Store sessions"
            )
        require(
            all(row[2:] == [count * LAYER_BYTES, 0] for row in calls),
            "Per-layer remote byte disagreement",
        )
        require(calls[-1][1] <= session["ns"], "Read after session completion")
        if len(members) == 2:
            both |= all(
                set(sizes) & (member - members[1 - index_member])
                for index_member, member in enumerate(members)
            )
    return (
        both,
        sum(row[2] for row in layers) // PAGE_BYTES,
        sum(row[1] - row[0] for row in layers) / 1e6,
    )


def measure(folder, cases, remote, paired):
    rows = records(folder / "requests.jsonl.gz")
    counters = json.loads((folder / "counters.json").read_text())
    before, after = counters["before"], counters["after"]
    require(
        not any(snap["unexpected_gpu_processes"] for snap in (before, after)),
        "Unexpected GPU worker at window boundary",
    )
    for side, count in [("A", 0), ("B", len(rows))]:
        require(
            after["servers"][side]["num_requests_total"]
            - before["servers"][side]["num_requests_total"]
            == count,
            f"Unexpected {side} request count",
        )
    rank_data = [
        (
            records(folder / f"sessions-{rank}.jsonl.gz"),
            records(folder / f"layers-{rank}.jsonl.gz"),
        )
        for rank in range(2)
    ]
    seen = Counter()
    used = [Counter(), Counter()]
    tiers = defaultdict(list)
    ledger = {}
    previous_end = before["end_ns"]
    for group, grouped in groupby(rows, key=lambda row: row["group"]):
        batch = list(grouped)
        require(len(batch) == (2 if paired else 1), "Unexpected request group size")
        start, end = (
            min(row["send_ns"] for row in batch),
            max(row["end_ns"] for row in batch),
        )
        require(
            previous_end <= start <= end <= after["ns"], "Overlapping client groups"
        )
        previous_end = end
        members = []
        tier = batch[0]["target"]
        for row in batch:
            case = cases[row["trace_row"], tier]
            require(
                row["target"] == tier
                and row["pages"] == case["pages"]
                and row["input_sha"] == case["input_sha"],
                "Changed input",
            )
            require(
                row["output_tokens"] == DECODE
                and row["first_chunk_tokens"] == 1
                and row["finish"]["type"] == "length"
                and row["retractions"] == 0,
                "Incomplete response",
            )
            require(
                row["prompt_tokens"] == row["pages"] * PAGE + SUFFIX
                and row["cached_tokens"] == row["pages"] * PAGE,
                "Unexpected hit length",
            )
            require(
                row["cache"]["device"] + row["cache"]["host"] == row["cached_tokens"],
                "Incomplete cache coverage",
            )
            if not paired:
                require(row["cache"]["device"] == 0, "Single included a resident page")
            members.append(set(case["keys"]))
            require(
                sum(remote[key] for key in members[-1]) == tier,
                "Manifest target mismatch",
            )
            identity = (row["repeat"], tier, row["trace_row"])
            require(identity not in ledger, "Repeated observation")
            ledger[identity] = row
        group_ranks = []
        for rank, (sessions, layers) in enumerate(rank_data):
            enclosed_sessions = [row for row in sessions if start <= row["ns"] <= end]
            enclosed_layers = [
                row for row in layers if start <= row[0] <= row[1] <= end
            ]
            used[rank].update(
                sessions=len(enclosed_sessions), layers=len(enclosed_layers)
            )
            audit = audit_batch(enclosed_sessions, enclosed_layers, members, remote)
            if not paired:
                require(
                    audit[1] == tier and len(enclosed_sessions) == 1,
                    "Single missed the target",
                )
            group_ranks.append(audit)
        require(
            group_ranks[0][:2] == group_ranks[1][:2],
            "Ranks disagree on batch membership or page count",
        )
        seen[tier] += len(batch)
        tiers[tier].append(
            dict(
                rows=batch,
                shared=group_ranks[0][0],
                pages=group_ranks[0][1],
                read_ms=max(result[2] for result in group_ranks),
            )
        )
    require(
        all(
            used[rank] == dict(sessions=len(sessions), layers=len(layers))
            for rank, (sessions, layers) in enumerate(rank_data)
        ),
        "Unattributed Store calls",
    )
    require(seen == {tier: 36 for tier in TIERS}, "Incomplete cohort")
    tier_stats = {}
    for tier, groups in tiers.items():
        cohort = [row for group in groups for row in group["rows"]]
        tier_stats[tier] = dict(
            requests=len(cohort),
            groups=len(groups),
            shared_groups=sum(group["shared"] for group in groups),
            actual_remote_pages_per_rank=dict(
                Counter(group["pages"] for group in groups)
            ),
            slower_rank_store_ms=distribution([group["read_ms"] for group in groups]),
            queue_ms=distribution([row["queue_s"] * 1000 for row in cohort]),
            warm_hash_mismatches=sum(
                row["output_sha"] != cases[row["trace_row"], tier]["warm_output_sha"]
                for row in cohort
            ),
            **{
                field: distribution([row[field] for row in cohort])
                for field in ("ttft_ms", "e2e_ms", "tpot_ms")
            },
        )
    reads = [row for _, layers in rank_data for row in layers]
    queue = overlap(queue_intervals(rows), reads)
    donor = [
        last - first
        for first, last in zip(before["donor_tx"], after["donor_tx"], strict=True)
    ]
    return dict(
        tiers=tier_stats,
        queue_overlap=queue,
        donor_tx_bytes=donor,
        donor_tx_over_remote=sum(donor) / queue["remote_bytes"],
        nic_rx_bytes={
            nic: after["nic"][nic]["PortRcvData"] - value["PortRcvData"]
            for nic, value in before["nic"].items()
        },
    ), ledger


def compare(baseline, alternative, tier, paired):
    require(baseline.keys() == alternative.keys(), "Arms cover different requests")
    differences = defaultdict(list)
    mismatches = 0
    for identity, direct in baseline.items():
        if direct["target"] != tier:
            continue
        trial = alternative[identity]
        require(
            (direct["input_sha"], direct["group"])
            == (trial["input_sha"], trial["group"]),
            "Unmatched input or group",
        )
        cluster = (
            tuple(
                sorted(
                    row["trace_row"]
                    for row in baseline.values()
                    if row["group"] == direct["group"]
                )
            )
            if paired
            else direct["trace_row"]
        )
        differences[cluster].append(trial["ttft_ms"] - direct["ttft_ms"])
        mismatches += direct["output_sha"] != trial["output_sha"]
    cluster_means = list(map(mean, differences.values()))
    rng = random.Random(27183)
    boot = sorted(
        mean(rng.choices(cluster_means, k=len(cluster_means))) for _ in range(10000)
    )
    return dict(
        mean_paired_ttft_delta_ms=mean(cluster_means),
        cluster_bootstrap_95_ms=[boot[249], boot[9749]],
        clusters=len(cluster_means),
        output_hash_mismatches=mismatches,
    )


def verify_page_check(arm, rank, check, reference, expected_reads=None):
    require(
        len(reference) >= 8
        and check["checked_bytes"] == len(reference) * PAGE_BYTES
        and check["page_sha256"] == reference
        and int(check["destination_gpu"]) == rank + 2,
        "Stored page digest or destination mismatch",
    )
    routes = check["relay_admissions"]
    hop = f"{rank}->{rank + 2}"
    if arm == "direct4":
        require(not routes, "Unexpected direct-path relay admission")
    else:
        require(
            set(routes) == {hop}
            and routes[hop]["requests"] > 0
            and routes[hop]["bytes"] == routes[hop]["requests"] * LAYER_BYTES,
            "Content check did not exercise the requested relay hop",
        )
    if expected_reads is not None:
        require(
            len(reference) == 48
            and routes.get(hop, {}).get("requests", 0) == LAYERS * expected_reads[arm],
            f"Unexpected 48-page relay count for {arm} rank {rank}",
        )


def verify_pages(root, names, expected_reads=None):
    reference = None
    for arm in names:
        for rank in range(2):
            check = json.loads((root / arm / f"byte-{rank}.json").read_text())
            if reference is None:
                reference = check["page_sha256"]
            verify_page_check(arm, rank, check, reference, expected_reads)


def summarize_phase(root, phase):
    cases = {
        (row["trace_row"], row["target"]): row
        for row in records(root / "cases.jsonl.gz")
    }
    remote = dict(records(root / "placement.jsonl.gz"))
    baseline = {}
    arms = {}
    names = ["direct4"]
    if (root / "relay25").is_dir() or (root / "relay50").is_dir():
        names.extend(["relay25", "relay50"])
    if (root / "adaptive").is_dir():
        names.append("adaptive")
    require(len(names) > 1, "No comparison arm")
    verify_pages(root, names)
    binding = None
    for arm in names:
        for rank in range(2):
            serving = json.loads((root / arm / f"rank-{rank}.json").read_text())[
                "serving"
            ]
            if binding is None:
                binding = serving["binding_sha256"]
            require(
                serving["binding_sha256"] == binding
                and serving["native_range_reads"] == "1"
                and serving["tp_rank"] == serving["gpu_id"] == rank,
                "Inconsistent serving build, Store mode or rank",
            )
        stats, ledger = measure(root / arm, cases, remote, phase == "pairs")
        if arm == "direct4" or (arm == "adaptive" and phase == "singles"):
            require(
                stats["donor_tx_bytes"] == [0, 0],
                "Unexpected direct-path donor traffic",
            )
        else:
            require(
                all(size > 0 for size in stats["donor_tx_bytes"]),
                "Missing NVLink donor traffic",
            )
        if arm == "direct4":
            baseline = ledger
        else:
            stats["compared_to_direct"] = {
                tier: compare(baseline, ledger, tier, phase == "pairs")
                for tier in TIERS
            }
        arms[arm] = stats
    return arms


def plot_deltas(summary, destination):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        1, 2, figsize=(9, 3.2), sharex=True, sharey=True, layout="constrained"
    )
    panels = [("singles", "One request"), ("pairs", "Two requests in one linker batch")]
    series = [
        ("relay25", "25% relay", 0.15, "o", "#27578b"),
        ("relay50", "50% relay", -0.15, "s", "#aa5126"),
        ("adaptive", "Adaptive relay", 0, "D", "#157353"),
    ]
    for axis, (phase, title) in zip(axes, panels, strict=True):
        axis.axvline(0, color="0.5", linestyle="--", linewidth=1)
        for arm, label, offset, marker, color in series:
            if arm not in summary[phase]:
                continue
            estimates = summary[phase][arm]["compared_to_direct"]
            points = [estimates[tier]["mean_paired_ttft_delta_ms"] for tier in TIERS]
            bounds = [estimates[tier]["cluster_bootstrap_95_ms"] for tier in TIERS]
            left = [point - low for point, (low, _) in zip(points, bounds, strict=True)]
            right = [
                high - point for point, (_, high) in zip(points, bounds, strict=True)
            ]
            positions = [index + offset for index in range(len(TIERS))]
            axis.errorbar(
                points,
                positions,
                xerr=[left, right],
                fmt=marker,
                color=color,
                label=label,
                capsize=3,
            )
        axis.set_title(title, fontsize=11)
        axis.set_yticks(range(len(TIERS)), labels=[str(tier) for tier in TIERS])
        axis.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Remote pages per request per rank")
    axes[0].legend(loc="best", frameon=False)
    figure.supxlabel("Mean paired TTFT difference from four-NIC direct (ms)")
    figure.savefig(destination, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    summary = {
        phase: summarize_phase(args.directory / phase, phase)
        for phase in ("singles", "pairs")
    }
    if args.plot:
        plot_deltas(summary, args.plot)
    print(json.dumps(summary, indent=2))
