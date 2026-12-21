"""Validate, archive and summarize TENT reader results using only the standard library."""

import argparse
import csv
import gzip
import json
import math
import random
import statistics as stats
from collections import defaultdict
from pathlib import Path

from bandwidth_run import GIB, NS, RAILS, config_for, delta, load, validate


def require(test, reason):
    if not test:
        raise ValueError(reason)


def groups(rows, keys):
    data = defaultdict(list)
    for row in rows:
        data[tuple(row[k] for k in keys)].append(row)
    return data


def bootstrap_ci(pairs, seed=1077, resamples=10000):
    """Paired nonparametric percentile CI for the median across independent blocks."""
    rng = random.Random(seed)
    if len(pairs) < 2:
        return (float("nan"), float("nan"))
    draws = sorted(
        stats.median(rng.choices(pairs, k=len(pairs))) for _ in range(resamples)
    )
    return draws[math.floor(0.025 * resamples)], draws[math.ceil(0.975 * resamples) - 1]


def paired(rows, baseline, treatment, label="p", field="gib_s"):
    by_block = defaultdict(dict)
    for row in rows:
        if row[label] not in (baseline, treatment):
            continue
        block = row["seed"]
        require(row[label] not in by_block[block], "duplicate point within block")
        by_block[block][row[label]] = row[field]
    require(
        all(baseline in v and treatment in v for v in by_block.values()),
        "incomplete paired block",
    )
    pairs = [
        v[treatment] / v[baseline]
        for v in by_block.values()
        if baseline in v and treatment in v
    ]
    require(len(pairs) > 0, "no complete paired blocks")
    lo, hi = bootstrap_ci(pairs)
    return dict(blocks=len(pairs), ratio=stats.median(pairs), lo=lo, hi=hi)


def read_records(source):
    if source.is_dir():
        for path in sorted(source.glob("[0-9][0-9][0-9][0-9]/result.json")):
            result = load(path)
            # Keep the raw counters, ordering and timing, omit resource identifiers.
            for sample in result["telemetry"]:
                if "pids" in sample:
                    sample["processes"] = len(set(sample.pop("pids")))
            yield result
    else:
        with gzip.open(source, "rt") as f:
            for line in f:
                yield json.loads(line)


def hardware(result, row):
    samples = result["telemetry"]
    if not samples:
        require(not result["spec"]["sample"], "missing telemetry")
        return
    start, end = samples[0], samples[-1]
    require(len(samples) == max(2, int(row["seconds_cfg"]) + 1), "missing samples")
    require(start["end"] < result["ranks"][0]["t0"], "late initial sample")
    require(
        end["start"] >= max(q["end"] for q in result["ranks"]), "early final sample"
    )
    require(
        all(len(s["clocks"]) == 4 for s in samples if "clocks" in s),
        "incomplete clock samples",
    )
    # The final probe is taken after the drain. A reader with a small
    # target may already have verified and released its GPU by then.
    # The runner checks every original PID against the launched processes.
    expected = len(result["ranks"])
    for sample in samples:
        count = sample.get("processes", expected)
        require(
            0 <= count <= expected
            and (
                count == expected
                or sample["end"] >= min(q["end"] for q in result["ranks"])
            ),
            "unexpected GPU process count",
        )
    for a, b in zip(samples, samples[1:]):
        require(a["start"] <= a["end"] <= b["start"], "inconsistent sample times")
        for key in ("recv", "send", "nv"):
            require(len(a[key]) == len(b[key]) == 4, "incomplete hardware counters")
            for x, y in zip(a[key], b[key]):
                for field, prev in x.items():
                    if field in ("rx", "tx"):
                        require(y[field] >= prev, "counter reset")
                    else:
                        require(y[field] == prev, "link error during window")
    elapsed = result["seconds"]
    for key, direction in (("recv", "rx"), ("send", "tx"), ("nv", "tx"), ("nv", "rx")):
        prefix = key + "_" + direction
        amount = 0
        for i, (x, y) in enumerate(zip(start[key], end[key])):
            value = y[direction] - x[direction]
            amount += value
            row[f"{prefix}_{i if key=='nv' else RAILS[i]}"] = value / GIB / elapsed
        row[prefix] = amount / GIB / elapsed
    row["donor_tx"] = row["nv_tx_0"] + row["nv_tx_1"]
    row["nic_ratio"] = row["recv_rx"] / row["gib_s"]
    row["wire_skew"] = (row["recv_rx"] - row["send_tx"]) / row["gib_s"]
    row["relay_skew"] = row["donor_tx"] / row["gib_s"] - row["fraction"]
    if "pcie_kB_s" in start:
        require(
            all(len(s["pcie_kB_s"]) == 4 for s in samples), "incomplete PCIe counters"
        )
        if len(samples) > 2:
            # First and last samples deliberately bracket the timed window.
            for i in range(4):
                row[f"pcie_rx_{i}_kB_s"] = stats.median(
                    s["pcie_kB_s"][i]["rx"] for s in samples[1:-1]
                )
    row["max_sample_ms"] = max(s["end"] - s["start"] for s in samples) / 1e6


def summarize(result):
    spec = result["spec"]
    ranks = result["ranks"]
    require([r["rank"] for r in ranks] == spec["ranks"], "bad rank set")
    t0 = ranks[0]["t0"]
    end = max(r["end"] for r in ranks)
    elapsed = (end - t0) / NS
    require(elapsed == result["seconds"], "duration mismatch")
    total = sum(r["bytes"] for r in ranks)
    require(math.isclose(total / GIB / elapsed, result["gib_s"]), "aggregate mismatch")
    arm = spec["arm"]
    row = dict(
        name=result["name"],
        block=spec.get("block", 0),
        seed=spec["seed"],
        ranks="".join(str(i) for i in spec["ranks"]),
        arm=arm,
        point=str(spec["k"]) if arm == "fixed" else arm,
        n=spec["n"],
        length=spec["length"],
        w=spec["w"],
        k=spec["k"],
        p=spec["p"],
        chunks=spec["chunks"],
        metrics=spec["metrics"],
        sample=spec["sample"],
        seconds_cfg=spec["seconds"],
        seconds=elapsed,
        bytes=total,
        gib_s=result["gib_s"],
        cpu_s_per_gib=sum(r["cpu_s"] for r in ranks) * GIB / total,
        p99_ms=max(r["p99_ns"] for r in ranks) / 1e6,
        start_skew_us=max(r["start"] - t0 for r in ranks) / 1e3,
    )
    if "assigned_workers" in spec:
        require(
            all(r.get("assigned_workers") == spec["assigned_workers"] for r in ranks),
            "incorrect worker control",
        )
        row["point"] = f"A{spec['assigned_workers']}"
        row["assigned_workers"] = spec["assigned_workers"]
    if "path" in spec:
        row["point"] = spec["path"]
        row["path"] = spec["path"]
        for i, name in enumerate(spec["flows"]):
            row[f"flow_{i}"] = name
            row[f"flow_{i}_gib_s"] = (
                sum(r["flows"][i]["bytes"] for r in ranks) / GIB / elapsed
            )
    if "ks" in spec:
        row["k0"], row["k1"] = spec["ks"]
        row["point"] = "/".join(map(str, spec["ks"]))
    if "eighths" in spec:
        # One 18 MiB owner has k=1 for any nonzero prefix. Keep these
        # separate in points.csv, including in the single-owner case.
        row["point"] = f"{spec['eighths']}/8"
    if "cost_step" in spec:
        # The original and length-adjusted profiles both use the same
        # calibrated executor, even when the fitted correction is zero.
        require(arm == "calibrated", "cost correction needs an allocation")
        row["point"] = "adjusted"
    if "switch" in spec:
        row["point"] = spec["switch"]["point"]
        row["shift"] = spec["switch"]["shift"]
    relay = 0
    for r in ranks:
        require(r["verified"] and r["t0"] == t0, "not verified or unsynchronized")
        require(t0 <= r["start"] <= t0 + 1_000_000, "start skew")
        # The completion clock is sampled before freeBatch. A last batch can
        # finish just before the deadline and release its handle just after it.
        # Do not pad the elapsed time or add another batch in this case.
        require(
            r["end"] >= r["start"]
            and r["end"]
            >= t0 + spec["measure_ns"] - min(1_000_000, spec["measure_ns"] // 1000),
            "unfinished window",
        )
        if spec["measure_ns"] and "bins_100ms" in r:
            require(sum(r["bins_100ms"]) == r["batches"], "missing time bins")
        cfg = config_for(spec, "reader", r["rank"], Path("/dev/shm/PRIVATE/rails"))
        validate(spec, r, cfg)
        d = delta(r)
        done = d.get("completed", 0)
        relay += done
        prefix = "r" + str(r["rank"]) + "_"
        row[prefix + "gib_s"] = r["bytes"] / GIB / elapsed
        row[prefix + "fraction"] = done / r["bytes"]
        row[prefix + "p50_ms"] = r["p50_ns"] / 1e6
        row[prefix + "p95_ms"] = r["p95_ns"] / 1e6
        row[prefix + "p99_ms"] = r["p99_ns"] / 1e6
        row[prefix + "batches"] = r["batches"]
        row[prefix + "feedback"] = d.get("feedback", 0)
        if r["after"].get("metrics"):
            row[prefix + "peak"] = r["after"]["peak"]
            for key in ("wait", "active", "rdma", "nvlink"):
                ns = d[key + "_ns"]
                row[prefix + key + "_mean"] = ns / (r["end"] - t0)
                if d["started"]:
                    row[prefix + key + "_us"] = ns / d["started"] / 1e3
        if "bins_100ms" in r and spec["measure_ns"] > 0:
            whole = spec["measure_ns"] // 100_000_000
            row[prefix + "steady_bytes"] = (
                sum(r["bins_100ms"][:whole]) * spec["length"] * spec["n"]
            )
    if (
        "path" not in spec
        and "switch" not in spec
        and spec["measure_ns"] >= 100_000_000
    ):
        row["steady_gib_s"] = (
            sum(row["r" + str(r["rank"]) + "_steady_bytes"] for r in ranks)
            / GIB
            / (spec["measure_ns"] // 100_000_000 / 10)
        )
    row["fraction"] = relay / total
    hardware(result, row)
    if row.get("path") == "V" and row["sample"]:
        row["relay_skew"] = row["donor_tx"] / row["gib_s"] - 1
    return row


def report(rows):
    dims = ["ranks", "n", "length", "w", "point", "p", "metrics", "sample"]
    if any("shift" in r for r in rows):
        rows = [dict(r, shift=r.get("shift", "")) for r in rows]
        dims.append("shift")
    print(*dims, "repeats median_G min_G max_G max_rank_p99_ms cpu_s_per_GiB")
    for key, block in sorted(groups(rows, dims).items()):
        g = [r["gib_s"] for r in block]
        print(
            *key,
            len(block),
            *[
                round(x, 4)
                for x in (
                    stats.median(g),
                    min(g),
                    max(g),
                    stats.median(r["p99_ms"] for r in block),
                    stats.median(r["cpu_s_per_gib"] for r in block),
                )
            ],
        )


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        out = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        out.writeheader()
        out.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    records = list(read_records(args.source))
    require(records, "no results")
    if args.plan:
        from bandwidth_run import expand

        expected = load(args.plan)
        require(len(expected) == len(records), "plan not complete")
        for i, (raw, record) in enumerate(zip(expected, records)):
            require(
                f"{i:04d}" == record["name"] and expand(raw) == record["spec"],
                "plan mismatch",
            )
    rows = [summarize(r) for r in records]
    report(rows)
    if args.csv:
        write_csv(args.csv, rows)
    if args.archive:
        with gzip.GzipFile(filename=str(args.archive), mode="wb", mtime=0) as f:
            for record in records:
                f.write(
                    (
                        json.dumps(
                            record,
                            separators=(",", ":"),
                            sort_keys=True,
                            allow_nan=False,
                        )
                        + "\n"
                    ).encode()
                )


if __name__ == "__main__":
    main()
