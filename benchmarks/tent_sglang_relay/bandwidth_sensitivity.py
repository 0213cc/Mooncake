"""Sensitivity of full-request TTFT differences to serving order and restarts."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from bandwidth_replay import balanced_order
from prefix_summary import require

PAIRS = (("direct", "relay"), ("shared", "relay"), ("direct", "shared"))


def run_values(arm, natural):
    """Return per-restart averages in milliseconds, including scheduled TTFT."""
    if natural:
        stats = arm["summary"]["all"]
        queue = stats["queue_ms"]["mean"]
        scheduled = stats["scheduled_ttft_ms"]["mean"]
        remote = sum(arm["rank_bytes"])
        requests = stats["requests"]
    else:
        stats = arm["requests"]["metrics"]
        queue = stats["queue_ms"]["mean"]
        scheduled = arm["scheduled_ttft_ms"]["mean"]
        remote = arm["remote_bytes"]
        requests = arm["requests"]["completed"]
    ttft = stats["ttft_ms"]
    require(
        requests == (5760 if natural else 7200) and remote > 0, "Incomplete workload"
    )
    return dict(
        mean_ms=ttft["mean"],
        p50_ms=ttft["p50"],
        p95_ms=ttft["p95"],
        p99_ms=ttft["p99"],
        scheduled_ms=scheduled,
        queue_ms=queue,
        outside_queue_ms=ttft["mean"] - queue,
        e2e_ms=stats["e2e_ms"]["mean"],
        remote_mib_per_request=remote / (requests * (1 << 20)),
    )


def compare(order, values, base, test):
    """Keep coupled observations from a single serving block together."""
    ahead = [list(b).index(test) < list(b).index(base) for b in order]
    fields = values[order[0][base]]
    for key in fields:
        changes = [
            values[block[test]][key] - values[block[base]][key] for block in order
        ]
        require(all(math.isfinite(y) for y in changes), "Non-finite change")
        dropped = [mean(changes[:i] + changes[i + 1 :]) for i in range(len(order))]
        yield dict(
            base=base,
            test=test,
            measure=key,
            blocks=len(changes),
            mean_delta=mean(changes),
            omit_one_min=min(dropped),
            omit_one_max=max(dropped),
            test_before_blocks=sum(ahead),
            test_before_delta=mean(x for x, early in zip(changes, ahead) if early),
            test_after_delta=mean(x for x, early in zip(changes, ahead) if not early),
            **{f"block_{i+1}": x for i, x in enumerate(changes)},
        )


def analyze(root):
    order = json.loads((root / "order.json").read_text())
    require(
        len(order) in (3, 6)
        and [list(b.items()) for b in order]
        == [list(b.items()) for b in balanced_order()[: len(order)]],
        "Expected complete balanced restart blocks",
    )
    summary = json.loads((root / "summary.json").read_text())
    natural = "deltas" in summary
    values = {name: run_values(run, natural) for name, run in summary["arms"].items()}
    require(set(values) == {name for b in order for name in b.values()}, "Run mismatch")
    for base, test in PAIRS:
        label = f"{test}_vs_{base}"
        reference = (
            summary["deltas"][label]["all"]["deltas_ms"]
            if natural
            else summary["blocks"][test if base == "direct" else label]["all"][
                "changes"
            ]["ttft_ms_mean"]["delta_ms"]
        )
        require(len(reference) == len(order), "Incomplete contrast")
        for entry in compare(order, values, base, test):
            if entry["measure"] == "mean_ms":
                require(
                    all(
                        math.isclose(delta, entry[f"block_{i+1}"], abs_tol=1e-9)
                        for i, delta in enumerate(reference)
                    ),
                    "Inconsistent paired TTFT",
                )
            yield entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    rows = list(analyze(opts.root))
    with opts.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
