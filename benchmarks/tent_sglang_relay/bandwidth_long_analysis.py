"""Check timing, completion and returned bytes in the single-prefix study."""

import argparse
from pathlib import Path
from statistics import mean

from bandwidth_backlog import analyze_window
from bandwidth_lengths import RATES, SECONDS, SHAPES
from bandwidth_long import CONTROLS, inputs, read_run, verify
from bandwidth_long_reads import subsets
from bandwidth_open import LAYERS, NS, PAGE_BYTES, load, records, require
from bandwidth_prefill import compare, stats
from bandwidth_share import write_csv
from bandwidth_spacing import prepare
from bandwidth_timeline import FIELDS, matched, metrics


def windows(rows, shape, start):
    pending = 0
    for i, code in enumerate(shape):
        begin, end = start + i * SECONDS * NS, start + (i + 1) * SECONDS * NS
        group = [r for r in rows if r["window"] == i]
        require(
            len(group) == RATES[code] * SECONDS
            and all(r["spacing"] == code for r in group),
            "Wrong window or rate",
        )
        # Requests that finish on a boundary count towards the next window.
        completed = sum(begin <= r["end_ns"] < end for r in rows)
        planned = sum(r["pages"] for r in group) * 2 * PAGE_BYTES
        closing = pending + len(group) - completed
        require(
            closing == sum(r["window"] <= i and r["end_ns"] >= end for r in rows),
            "Completion precedes scheduled arrival",
        )
        yield dict(
            window=i,
            spacing=code,
            rate=RATES[code],
            completed=completed,
            completed_rps=completed / SECONDS,
            pending_begin=pending,
            pending_end=closing,
            expected_bytes=planned,
            remote_bytes=sum(r["remote_bytes"] for r in group),
            full=sum(bool(r["group"]) for r in group),
            **analyze_window(group, RATES[code]),
        )
        pending = closing


def timeline(block, base, test, left, right):
    for (code, members, pages), pairs in sorted(matched(left, right).items()):
        for layer in range(1, LAYERS + 1):
            report = dict(
                block=block,
                base=base,
                test=test,
                spacing=code,
                members=members,
                pages=pages,
                requests=len(pairs),
                layer=layer,
            )
            for label, j in (("base", 0), ("test", 1)):
                samples = zip(*(metrics(p[j], layer) for p in pairs), strict=True)
                for field, vals in zip(FIELDS, samples, strict=True):
                    report[f"{label}_{field}_ms"] = round(mean(vals), 6)
            yield report


def analyze(root):
    source, order = verify(root)
    cases, end = inputs(root)
    ref = load(root / "reference.json")
    report = load(root / "summary.json")
    tables = {
        k: [] for k in ("activity", "windows", "timeline", "prefill", "prefill-outputs")
    }
    for index, (b, shape) in enumerate(zip(order, SHAPES, strict=True), 1):
        data, complete = {}, {}
        for arm, name in b.items():
            rows, r, end = read_run(
                root, cases, arm, name, shape, source["plan"], ref, end
            )
            data[arm] = rows
            path = root / name
            tag = dict(block=index, arm=arm, run=name)
            require(
                r["activity"] == report["arms"][name]["activity"],
                "Store byte count or interval mismatch",
            )
            tables["activity"].append(dict(**tag, **r["activity"]))
            start = load(path / "window.json")["start_ns"]
            tables["windows"].extend(
                dict(**tag, **v) for v in windows(rows, shape, start)
            )
            prefill = records(path / "prefill.jsonl.gz")
            require(sum(p[0] for p in prefill) == len(rows), "Incomplete prefill log")
            # A split or partial read breaks the order-based TP0 join. Retain
            # every input in the main result and skip that join for this run.
            if not all(r["group"] for r in rows):
                continue
            prepare(rows, prefill)
            complete[arm] = dict(subsets(rows))
            for code, selection in complete[arm].items():
                values = stats(selection)
                refval = r["summary"][code]
                require(
                    values["joint"] == refval["joint"]
                    and abs(values["ttft_ms"] - refval["ttft_ms"]["mean"]) < 1e-7
                    and abs(
                        values["ttft_ms"]
                        - sum(
                            values[k + "_ms"]
                            for k in ("queue", "before", "store", "gap", "after")
                        )
                    )
                    < 1e-7,
                    "Prefill count or time partition mismatch",
                )
                tables["prefill"].append(
                    dict(**tag, shape=shape, spacing=code, **values)
                )
        for a, c in CONTROLS:
            tables["timeline"].extend(timeline(index, b[a], b[c], data[a], data[c]))
            if a in complete and c in complete:
                for code in RATES:
                    tables["prefill-outputs"].append(
                        dict(
                            base=b[a],
                            test=b[c],
                            spacing=code,
                            **compare(complete[a][code], complete[c][code]),
                        )
                    )
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    for label, contents in analyze(args.root).items():
        if contents:
            write_csv(args.dest / f"{label}.csv", contents)
