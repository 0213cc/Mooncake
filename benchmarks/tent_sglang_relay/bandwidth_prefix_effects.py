"""Descriptive prefix-level checks for SGLang's single-input study.

Keep every request, including first cycles. Prefixes recur at the same positions
in the arrival list. Counts by prefix are not independent experimental units.
"""

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from analyze import read_shards
from bandwidth_comparisons import checked
from bandwidth_lengths import LENGTHS, RATES, SECONDS, SHAPES, audit
from bandwidth_long import CONTROLS, inputs, read_run
from bandwidth_open import NS, load, records, require
from bandwidth_prefill import idle
from bandwidth_share import write_csv
from bandwidth_spacing import prepare


def group(left, right):
    result = defaultdict(list)
    for a, b in zip(left, right, strict=True):
        require(
            all(
                a[k] == b[k]
                for k in (
                    "index",
                    "prompt",
                    "spacing",
                    "input_sha",
                    "pages",
                    "offset_ns",
                )
            ),
            "Unpaired inputs",
        )
        result[a["spacing"], a["prompt"]].append(
            (b["ttft_ms"] - a["ttft_ms"], b["output_sha"] != a["output_sha"])
        )
    return result


def mirrors(rows, code):
    """Match repeated windows of the same arm by input and relative time."""
    by_window = defaultdict(list)
    for row in rows:
        if row["spacing"] == code:
            by_window[row["window"]].append(row)
    require(len(by_window) == 2, "Missing mirrored window")
    i, j = sorted(by_window)
    require(i + j == 5, "Unexpected window positions")
    left, right = by_window[i], by_window[j]
    require(len(left) == len(right) == SECONDS * RATES[code], "Truncated window")
    for a, b in zip(left, right, strict=True):
        require(
            a["input_sha"] == b["input_sha"]
            and a["prompt"] == b["prompt"]
            and b["offset_ns"] - a["offset_ns"] == (j - i) * SECONDS * NS,
            "Incorrect repeated input",
        )
    return dict(
        spacing=code,
        first=i,
        second=j,
        pairs=len(left),
        different=sum(
            a["output_sha"] != b["output_sha"] for a, b in zip(left, right, strict=True)
        ),
        ttft_delta_ms=mean(
            b["ttft_ms"] - a["ttft_ms"] for a, b in zip(left, right, strict=True)
        ),
    )


def repeatability(root):
    _, order = checked(root, None)
    prompts, _ = inputs(root)
    for block, (b, shape) in enumerate(zip(order, SHAPES, strict=True), 1):
        for arm, name in b.items():
            rows = audit(list(read_shards(root / name, "requests")), prompts, shape)
            for code in RATES:
                yield dict(block=block, arm=arm, run=name, **mirrors(rows, code))


def by_context(observations):
    """Compare repeated executions of one exact input, across all rates and arms."""
    grouped = defaultdict(list)
    isolated, outputs, direct = set(), set(), set()
    identity = set()
    for arm, row in observations:
        identity.add((row["input_sha"], row["prompt"], row["pages"]))
        require(row.get("group"), "Incomplete Store membership")
        alone = len(row["group"]) == 1 and idle(row)
        digest = row["output_sha"]
        outputs.add(digest)
        if arm == "direct":
            direct.add(digest)
        if alone:
            isolated.add(digest)
        grouped[arm, row["spacing"]].append((alone, digest))
    require(len(identity) == 1 and direct, "Different inputs or missing direct arm")
    _, prompt, pages = identity.pop()
    for (arm, spacing), samples in sorted(grouped.items()):
        # Never vote for a reference when repeated isolated executions disagree.
        comparable = len(isolated) == 1
        yield dict(
            prompt=prompt,
            pages=pages,
            arm=arm,
            spacing=spacing,
            requests=len(samples),
            isolated=sum(single for single, _ in samples),
            outputs_all=len(outputs),
            outputs_isolated=len(isolated),
            outputs_direct=len(direct),
            different_from_isolated=(
                sum(d not in isolated for _, d in samples) if comparable else None
            ),
            absent_in_direct=sum(d not in direct for _, d in samples),
        )


def joined(root):
    """Join complete Store reads to prefill events independently in each arm."""
    _, order = checked(root, None)
    prompts, end = inputs(root)
    plan = load(root / "source.json")["plan"]
    ref = load(root / "reference.json")
    for block, shape in zip(order, SHAPES, strict=True):
        runs = {}
        for arm, name in block.items():
            rows, _, end = read_run(root, prompts, arm, name, shape, plan, ref, end)
            prepare(rows, records(root / name / "prefill.jsonl.gz"))
            runs[arm] = rows
        yield runs


def contexts(blocks):
    observations = defaultdict(list)
    for runs in blocks:
        for arm, rows in runs.items():
            for row in rows:
                observations[row["prompt"], row["pages"]].append((arm, row))
    require(len(observations) == 2 * len(LENGTHS), "Missing prefix length")
    for key in sorted(observations):
        yield from by_context(observations[key])


def common_reads(runs):
    """Secondary subset only. Never condition the comparison on output agreement."""
    arms = ("direct", "relay", "fixed")
    require(set(runs) == set(arms), "Need all three arms")
    ids = ("input_sha", "spacing", "offset_ns", "index")
    for triple in zip(*(runs[a] for a in arms), strict=True):
        require(
            all(len({r[k] for r in triple}) == 1 for k in ids),
            "Different planned inputs",
        )
        if all(len(r["group"]) == 1 and idle(r) for r in triple):
            yield dict(zip(arms, triple, strict=True))


def isolated_deltas(blocks):
    fields = ("ttft", "queue", "before", "store", "gap", "after", "e2e", "tpot")
    for block, runs in enumerate(blocks, 1):
        common = list(common_reads(runs))
        for code, rate in RATES.items():
            items = [p for p in common if p["direct"]["spacing"] == code]
            for base, test in CONTROLS:
                require(items, "No common isolated inputs")
                values = {
                    k + "_delta_ms": mean(
                        t[test][k + "_ms"] - t[base][k + "_ms"] for t in items
                    )
                    for k in fields
                }
                require(
                    math.isclose(
                        sum(values[k + "_delta_ms"] for k in fields[1:6]),
                        values["ttft_delta_ms"],
                        abs_tol=1e-7,
                    ),
                    "Non-additive isolated timeline",
                )
                yield dict(
                    block=block,
                    spacing=code,
                    base=base,
                    test=test,
                    planned=2 * rate * SECONDS,
                    matched=len(items),
                    different=sum(
                        t[test]["output_sha"] != t[base]["output_sha"] for t in items
                    ),
                    **values,
                )


def summarize(values, count):
    require(
        len(values) == len(SHAPES) and all(len(v) == count for v in values),
        "Incomplete prefix",
    )
    changes = [mean(d for d, _ in v) for v in values]
    return dict(
        requests_per_arm=len(values) * count,
        delta_ms=mean(changes),
        median_pair_delta_ms=median(d for v in values for d, _ in v),
        faster_blocks=sum(d < 0 for d in changes),
        faster_pairs=sum(d < 0 for v in values for d, _ in v),
        different_outputs=sum(x for v in values for _, x in v),
        **{f"block_{i}_ms": d for i, d in enumerate(changes, 1)},
    )


def analyze(root):
    report, order = checked(root, None)
    prompts, _ = inputs(root)
    by_prefix = defaultdict(list)
    for b, shape in zip(order, SHAPES, strict=True):
        runs = {
            arm: audit(list(read_shards(root / name, "requests")), prompts, shape)
            for arm, name in b.items()
        }
        for base, test in CONTROLS:
            for (code, i), values in group(runs[base], runs[test]).items():
                by_prefix[base, test, code, i].append(values)
    for base, test in CONTROLS:
        for code, rate in RATES.items():
            n, remainder = divmod(2 * SECONDS * rate, len(prompts))
            require(not remainder, "Incomplete cycles")
            rows = [
                dict(
                    base=base,
                    test=test,
                    spacing=code,
                    prompt=i,
                    pages=length if code == "L" else length // 2,
                    **summarize(by_prefix[base, test, code, i], n),
                )
                for i, length in enumerate(LENGTHS)
            ]
            target = report["deltas"][test + "_vs_" + base][code]["deltas_ms"]
            require(
                all(
                    math.isclose(
                        mean(r[f"block_{j}_ms"] for r in rows), x, abs_tol=1e-8
                    )
                    for j, x in enumerate(target, 1)
                ),
                "Prefix means disagree with the full comparison",
            )
            yield from rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--mirrors", type=Path)
    cli.add_argument("--contexts", type=Path)
    cli.add_argument("--isolated", type=Path)
    args = cli.parse_args()
    write_csv(args.output, list(analyze(args.root)))
    if args.mirrors is not None:
        write_csv(args.mirrors, list(repeatability(args.root)))
    if args.contexts is not None or args.isolated is not None:
        blocks = list(joined(args.root))
        if args.contexts is not None:
            write_csv(args.contexts, list(contexts(blocks)))
        if args.isolated is not None:
            write_csv(args.isolated, list(isolated_deltas(blocks)))
