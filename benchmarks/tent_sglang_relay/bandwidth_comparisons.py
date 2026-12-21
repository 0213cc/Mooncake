"""Cross-check published SGLang tables and export only within-block contrasts."""

import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import mean

from analyze import read_shards
from bandwidth_activity import activity
from bandwidth_open import NS, effect, load, require, sha256
from bandwidth_share import PROFILES


def checked(root, previous):
    manifest = load(root / "sha256.json")
    names = {
        str(f.relative_to(root))
        for f in root.rglob("*")
        if f.is_file() and f.name != "sha256.json" and f.suffix not in (".md", ".svg")
    }
    require(names == set(manifest), f"Unexpected archive contents in {root}")
    for file, digest in manifest.items():
        require(sha256(root / file) == digest, f"Changed file {root / file}")
    if previous is not None and (root / "source.json").is_file():
        source = load(root / "source.json")
        require(
            source["previous_summary_sha256"] == sha256(previous / "summary.json"),
            "Incorrect predecessor or changed results",
        )
    profile = root / "profile.json"
    if not profile.exists():
        profile = root / "relay.json"
    require(sha256(profile) == PROFILES["relay"], "Inconsistent relay calibration")
    data = load(root / "summary.json")
    order = load(root / "order.json")
    ids = [name for block in order for name in block.values()]
    require(
        len(order) == 6 and len(ids) == len(set(ids)) and set(ids) == set(data["arms"]),
        "Expected six complete blocks",
    )
    return data, order


def averages(summary, order, arm, subset):
    stats = summary["pooled"][arm][subset]
    paired = "blocks" in summary
    runs = [summary["arms"][block[arm]] for block in order]
    if paired:
        count = summary["pooled"][arm]["requests"]
        remote = sum(r["remote_bytes"] for r in runs)
        queue = 1000 * stats["queue_s"]["mean"]
    else:
        count = stats["requests"]
        remote = (
            sum(sum(r["rank_bytes"]) for r in runs)
            if subset == "all"
            else stats["remote_bytes"]
        )
        queue = stats["queue_ms"]["mean"]
    return count, remote, queue, stats["ttft_ms"]


def run_rates(folder, summary):
    """Use call time unions. A mixed or unassignable cohort has no rate."""
    rates = {}
    if "blocks" in summary:
        # The original paired replay also has local KV. Count only remote
        # bytes, keeping the entire duration of each mixed Store call.
        for name, run in summary["arms"].items():
            path = folder / name
            window = load(path / "evidence.json")["window"]
            start = window["start_ns"]
            end = max(window["end_ns"], start + round(window["offered_s"] * NS))
            totals = activity(
                [read_shards(path, f"layers-{i}") for i in (0, 1)], (start, end)
            )
            require(
                totals["rank0_bytes"] + totals["rank1_bytes"] == run["remote_bytes"],
                "Paired call byte mismatch",
            )
            rates[name, "all"] = totals["active_gib_s"]
        return rates

    with (folder / "activity.csv").open() as f:
        for row in csv.DictReader(f):
            name = row["run"]
            run = summary["arms"][name]
            require(
                (name, "all") not in rates
                and [int(row[f"rank{i}_bytes"]) for i in (0, 1)] == run["rank_bytes"],
                "Duplicate or inconsistent Store record",
            )
            rates[name, "all"] = float(row["active_gib_s"])
            for code, record in run.get("active", {}).items():
                rates[name, code] = record["active_gib_s"]
            for code, speed in run.get("active_gib_s", {}).items():
                rates[name, code] = speed
    require(
        len([1 for _, key in rates if key == "all"]) == len(summary["arms"]),
        "Incomplete Store records",
    )
    if (folder / "pairing.csv").exists():
        with (folder / "pairing.csv").open() as f:
            for row in csv.DictReader(f):
                key = (row["run"], row["spacing"])
                if row["active_gib_s"]:
                    require(key not in rates, "Duplicate cohort")
                    rates[key] = float(row["active_gib_s"])
    return rates


def rate_contrast(rates, order, base, test, subset):
    pairs = [
        (rates.get((block[base], subset)), rates.get((block[test], subset)))
        for block in order
    ]
    both = [(a, b) for a, b in pairs if a is not None and b is not None]
    result = dict(
        active_blocks=len(both),
        base_active_gib_s=None,
        test_active_gib_s=None,
        active_change_pct=None,
        active_low_pct=None,
        active_high_pct=None,
    )
    if len(both) != len(order):
        return result
    require(
        all(math.isfinite(x) and x > 0 for pair in both for x in pair),
        "Invalid Store rate",
    )
    # Equal-weight paired changes. The bootstrap helper preserves input units.
    diff = effect([100 * (b / a - 1) for a, b in both])
    result.update(
        base_active_gib_s=mean(a for a, _ in both),
        test_active_gib_s=mean(b for _, b in both),
        active_change_pct=diff["mean_ms"],
        active_low_pct=diff["ci95_ms"][0],
        active_high_pct=diff["ci95_ms"][1],
    )
    return result


def contrast(summary, order, base, test, subset, sensitivity):
    if "blocks" in summary:
        key = test if base == "direct" else test + "_vs_" + base
        change = summary["blocks"][key][subset]
        deltas = change["changes"]["ttft_ms_mean"]["delta_ms"]
        low, high = change["paired_block_bootstrap_95_ms"]
    else:
        change = summary["deltas"][test + "_vs_" + base][subset]
        deltas = change["deltas_ms"]
        low, high = change["ci95_ms"]
    n, nb, q, b = averages(summary, order, base, subset)
    m, mb, r, t = averages(summary, order, test, subset)
    delta = t["mean"] - b["mean"]
    require(
        n == m > 0 and len(deltas) == len(order) and min(nb, mb) > 0,
        "Unequal request counts or missing remote reads",
    )

    def close(a, b):
        return math.isclose(a, b, abs_tol=1e-8)

    require(close(mean(deltas), delta), "Inconsistent paired mean")
    require(
        math.isfinite(low) and math.isfinite(high) and low <= high,
        "Invalid confidence interval",
    )
    for metric, expected in (
        ("mean_ms", delta),
        ("queue_ms", r - q),
        ("outside_queue_ms", delta - (r - q)),
    ):
        row = sensitivity.get((base, test, subset, metric))
        require(row is not None, f"Missing {metric}")
        require(close(float(row["mean_delta"]), expected), f"Inconsistent {metric}")
        if metric == "mean_ms":
            for i, d in enumerate(deltas, 1):
                require(close(d, float(row[f"block_{i}"])), "Restart mismatch")
    return dict(
        subset=subset,
        base=base,
        test=test,
        requests_per_arm=n,
        base_remote_mib=nb / n / 2**20,
        test_remote_mib=mb / n / 2**20,
        base_ttft_ms=b["mean"],
        test_ttft_ms=t["mean"],
        ttft_delta_ms=delta,
        ttft_change_pct=100 * delta / b["mean"],
        ci_low_ms=low,
        ci_high_ms=high,
        faster_blocks=sum(d < 0 for d in deltas),
        blocks=len(deltas),
        queue_delta_ms=r - q,
        outside_queue_delta_ms=delta - (r - q),
        pooled_p95_delta_ms=t["p95"] - b["p95"],
        pooled_p99_delta_ms=t["p99"] - b["p99"],
        e2e_delta_ms=summary["pooled"][test][subset]["e2e_ms"]["mean"]
        - summary["pooled"][base][subset]["e2e_ms"]["mean"],
    )


def study(folder, previous=None):
    summary, order = checked(folder, previous)
    if "pooled" not in summary:
        require("proceed" in summary, "Expected reader-only stage")
        return
    with (folder / "sensitivity.csv").open() as f:
        rows = list(csv.DictReader(f))
    sensitivity = {
        (r["base"], r["test"], r.get("cohort", "all"), r["measure"]): r for r in rows
    }
    require(len(rows) == len(sensitivity), "Duplicate sensitivity rows")
    pairs = {
        tuple(reversed(key.split("_vs_"))) if "_vs_" in key else ("direct", key)
        for key in summary.get("blocks", summary.get("deltas"))
    }
    subsets = {"all", "U", "P", "B", "L", "H"} & next(
        iter(summary["pooled"].values())
    ).keys()
    require(
        {(a, b, s) for a, b, s, m in sensitivity if m == "mean_ms"}
        == {(base, test, subset) for base, test in pairs for subset in subsets},
        "Missing or extra TTFT contrasts",
    )
    rates = run_rates(folder, summary)
    for base, test, subset, metric in sensitivity:
        if metric == "mean_ms":
            yield dict(
                study=folder.name,
                **contrast(summary, order, base, test, subset, sensitivity),
                **rate_contrast(rates, order, base, test, subset),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    values = []
    previous = None
    for folder in args.folders:
        values.extend(study(folder, previous))
        previous = folder
    require(values, "No SGLang comparisons")
    output = csv.DictWriter(sys.stdout, fieldnames=list(values[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(values)
