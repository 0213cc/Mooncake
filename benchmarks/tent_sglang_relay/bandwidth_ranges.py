"""Replay real Store ranges with two ranks and no receiver model or request queue."""

import argparse
import itertools
import json
import math
import random
from pathlib import Path
from statistics import mean

from analyze import distribution
from bandwidth_open import (
    LAYERS,
    LAYER_BYTES,
    NIC,
    PAGE_BYTES,
    SIZES,
    effect,
    load,
    records,
    require,
    sha256,
)
from bandwidth_replay import config_check
from bandwidth_share import PROFILES

ROUNDS = 40
WARM_ROUNDS = 2
COUNTS = (42, 48, 60, 90, 108)
RANK_CPUS = ((50, 69), (72, 91))
VISIBLE = "2,3,0,1"
ARMS = {"d": "direct", "c": "relay", "r": "ready"}
PROBES = (42, sum(SIZES) - 108)
MARKER = "NVLink copy after relay RDMA completion"


def order():
    return [
        {ARMS[c]: f"{c}{block:02d}" for c in group}
        for block, group in enumerate(("dcr", "crd", "rdc", "cdr", "drc", "rcd"), 1)
    ]


def workload(block):
    """Return pairs of (prefix start page ID, page count) in the shared order."""
    rng = random.Random(92710 + block)
    choices = {n: [] for n in COUNTS}
    for i, start in enumerate(itertools.accumulate((0, *SIZES[:-1]))):
        choices[SIZES[i]].append(start)
        if i + 1 < len(SIZES):
            choices[SIZES[i] + SIZES[i + 1]].append(start)
    remaining = {n: [] for n in COUNTS}
    rows = []
    for _ in range(WARM_ROUNDS + ROUNDS):
        sizes = list(COUNTS)
        rng.shuffle(sizes)
        for n in sizes:
            if not remaining[n]:
                remaining[n] = choices[n].copy()
                rng.shuffle(remaining[n])
            rows.append((remaining[n].pop(), n))
    split = WARM_ROUNDS * len(COUNTS)
    return rows[:split], rows[split:]


def read_config(config, rank, arm, profile, rails):
    require(
        config["transports"]["nvlink"]
        == dict(enable=True, relay_rdma_ready=arm == "ready"),
        "Wrong relay synchronization mode",
    )
    config_check(
        config, rank, "direct" if arm == "direct" else "relay", profile, 1, rails
    )


def validate_probe(probe, arm, rank, binding):
    require(
        probe["binding"] == binding
        and probe["rank"] == rank
        and probe["visible"] == VISIBLE
        and probe["cpus"] == list(RANK_CPUS[rank])
        and len(probe["thread_counts"]) == 2
        and min(probe["thread_counts"]) > 0
        and probe["route"] == ([] if arm == "direct" else [21] * LAYERS)
        and probe["ready_copies"] == (21 * LAYERS if arm == "ready" else 0),
        "Wrong library, mapping or diagnostic routing",
    )
    digest = probe["references"]
    require(
        len(digest) == 2
        and all(
            len(group) == max(COUNTS)
            and all(len(h) == 64 and int(h, 16) >= 0 for h in group)
            for group in digest
        )
        and digest[0] != digest[1],
        "Incomplete byte checks",
    )
    return digest


def paired_sessions(first, second, expected):
    """Reject overlap, mismatched paths and partial calls before reporting."""
    previous = 0
    for left, right, keys in zip(first, second, expected, strict=True):
        for row in (left, right):
            start, pages, begin, end, times = row
            require(
                (start, pages) == keys
                and 0 <= start <= sum(SIZES) - pages
                and pages in COUNTS
                and previous <= begin < end
                and len(times) == LAYERS
                and min(times) > 0
                and sum(times) <= end - begin,
                "Out-of-order or incomplete range read",
            )
        begin = min(left[2], right[2])
        previous = max(left[3], right[3])
        yield dict(
            pages=keys[1],
            begin=begin,
            end=previous,
            duration_ms=(previous - begin) / 1e6,
            skew_us=abs(left[2] - right[2]) / 1e3,
            calls_ms=max(sum(left[4]), sum(right[4])) / 1e6,
            nbytes=keys[1] * 2 * PAGE_BYTES,
        )


def summarize(rows):
    nbytes = sum(r["nbytes"] for r in rows)
    durations = [r["duration_ms"] for r in rows]
    return dict(
        sessions=len(rows),
        nbytes=nbytes,
        duration_ms=distribution(durations),
        calls_ms=distribution(r["calls_ms"] for r in rows),
        skew_us=distribution(r["skew_us"] for r in rows),
        active_gib_s=nbytes / 2**30 / (sum(durations) / 1e3),
    )


def check_samples(samples, begin, end, nbytes, relay):
    require(
        len(samples) >= 2
        and samples[0]["end_ns"] <= begin < end <= samples[-1]["ns"]
        and all(a["end_ns"] <= b["ns"] for a, b in zip(samples, samples[1:])),
        "Hardware samples do not surround measurement",
    )
    first, last = samples[0], samples[-1]
    for row in samples:
        require(
            set(row["nic"]) == set(NIC)
            and row["groups_ok"]
            and row["gpus"] == 4
            and row["donor"] == first["donor"]
            and row["donor"]["num_running_reqs"] == row["donor"]["num_queue_reqs"] == 0,
            "Unexpected GPU process or active donor",
        )
    rx = [
        last["nic"][nic]["PortRcvData"] - first["nic"][nic]["PortRcvData"]
        for nic in NIC
    ]
    tx = [b - a for a, b in zip(first["donor_tx"], last["donor_tx"], strict=True)]
    ratio = sum(tx) / nbytes
    require(
        len(tx) == 2
        and min(rx) > 0
        and 0.99 <= sum(rx) / nbytes <= 1.10
        and (min(tx) > 0 and 0.35 < ratio < 0.55 if relay else tx == [0, 0]),
        "Missing rails or unexpected volume",
    )
    return dict(
        samples=len(samples),
        rx=rx,
        donor_tx=tx,
        rx_ratio=sum(rx) / nbytes,
        relay_fraction=ratio,
    )


def read_run(folder, arm, block, binding, profile, reference):
    data = []
    for rank in (0, 1):
        cfg = load(folder / f"config-{rank}.json")
        read_config(cfg, rank, arm, profile, "RUN/rails")
        probe = load(folder / f"probe-{rank}.json")
        current = validate_probe(probe, arm, rank, binding)
        if reference is None:
            require(
                arm == "direct" and rank == 0 and block == 1, "Direct reference missing"
            )
            reference = current
        require(current == reference, "Page digests disagree with direct reads")
        data.append(records(folder / f"rank-{rank}.jsonl.gz"))
    rows = list(paired_sessions(*data, workload(block)[1]))
    begin, end = rows[0]["begin"], rows[-1]["end"]
    full = summarize(rows)
    full.update(
        begin=begin,
        end=end,
        wall_gib_s=full["nbytes"] / 2**30 / ((end - begin) / 1e9),
        hardware=check_samples(
            records(folder / "monitor.jsonl.gz"),
            begin,
            end,
            full["nbytes"],
            arm != "direct",
        ),
    )
    for n in COUNTS:
        selected = [r for r in rows if r["pages"] == n]
        require(len(selected) == ROUNDS, "Missing measured cases")
        full[str(n)] = summarize(selected)
    full["single_ms"] = mean(
        full[str(n)]["duration_ms"]["mean"] for n in (42, 48, 60, 48)
    )
    return full, reference


def contrasts(schedule, reports):
    results = {}
    for test, base in (("ready", "relay"), ("relay", "direct"), ("ready", "direct")):

        def differences(metric):
            return effect(
                [metric(reports[b[test]]) - metric(reports[b[base]]) for b in schedule]
            )

        result = {"single": differences(lambda r: r["single_ms"])}
        for n in COUNTS:
            result[str(n)] = differences(lambda r: r[str(n)]["duration_ms"]["mean"])
        results[test + "_vs_" + base] = result
    return results


def decision(schedule, reports, delta):
    control = mean(reports[b["relay"]]["single_ms"] for b in schedule)
    return (
        math.isfinite(control)
        and 0 < control
        and delta["mean_ms"] < 0
        and delta["ci95_ms"][1] < 0.01 * control
    )


def analyze(root):
    schedule = load(root / "order.json")
    require(
        [list(b.items()) for b in schedule] == [list(b.items()) for b in order()],
        "Unexpected restart order",
    )
    profile = load(root / "profile.json")
    require(sha256(root / "profile.json") == PROFILES["relay"], "Profile changed")
    source = load(root / "source.json")
    require(
        len(source["binding"]) == 64
        and source["binding"] != source["donor_binding"]
        and source["pages"] == sum(SIZES)
        and source["layer_size"] == LAYER_BYTES,
        "Expected a new build with the unchanged snapshot",
    )
    ref = None
    reports = {}
    end = source["previous_end_ns"]
    for i, b in enumerate(schedule, 1):
        for arm, name in b.items():
            run, ref = read_run(root / name, arm, i, source["binding"], profile, ref)
            require(end < run["begin"], "Runs are out of order")
            reports[name] = run
            end = run["end"]
    effects = contrasts(schedule, reports)
    return dict(
        arms=reports,
        deltas=effects,
        proceed=decision(schedule, reports, effects["ready_vs_relay"]["single"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(analyze(parser.parse_args().root), indent=2, allow_nan=False))
