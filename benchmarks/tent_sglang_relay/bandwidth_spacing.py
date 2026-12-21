"""Check equal-rate requests against TP0 prefill logs and quantify startup sensitivity."""

import argparse
import gzip
import json
from pathlib import Path

from bandwidth_arrivals import BATCH_SHAPES, COUNT, SHAPES, read_arrivals
from bandwidth_open import PAGE, SERIAL, SIZES, SUFFIX, load, records, require
from bandwidth_prefill import PREFILL, annotate, compare, stats
from bandwidth_share import inputs, write_csv
from bandwidth_timeline import attach

SERVER = dict(
    disable_overlap_schedule=False,
    enable_dp_attention=False,
    enable_pdmux=False,
    enable_unified_cache_external_linker=True,
    enable_mixed_chunk=False,
    disaggregation_mode="null",
    speculative_algorithm=None,
    tp_size=2,
    pp_size=1,
    chunked_prefill_size=8192,
    max_prefill_tokens=16384,
)


def extract(lines, serial_pages=SIZES):
    """Retain six anonymous counters per measured prefill and verify the launch."""
    args = []
    pool = False
    data = []
    for line in lines:
        if b"'disable_overlap_schedule':" in line:
            args.append(line)
        pool |= b"max_total_num_tokens=65536," in line
        if b"TP0] Prefill batch" in line:
            match = PREFILL.search(line)
            require(match is not None, "Unrecognized prefill log")
            data.append(list(map(int, match.groups())))
    require(
        pool
        and len(args) == 1
        and all(f"{k!r}: {v!r},".encode() in args[0] for k, v in SERVER.items()),
        "Unexpected scheduler configuration",
    )
    require(
        [v[:3] for v in data[:2]] == [[1, 7, 0], [1, 1, 0]]
        and [v[:3] for v in data[-SERIAL:]]
        == [[1, SUFFIX, n * PAGE] for n in serial_pages[:SERIAL]],
        "Unexpected setup or serial controls",
    )
    measured = data[2:-SERIAL]
    require(sum(row[0] for row in measured) == 4 * COUNT, "Missing prefill")
    return measured


def pack(folder, dest, serial_pages=SIZES):
    with (folder / "B.log").open("rb") as stream:
        rows = extract(stream, serial_pages)
    encoded = b"".join((json.dumps(r) + "\n").encode() for r in rows)
    dest.write_bytes(gzip.compress(encoded, mtime=0))


def prepare(rows, prefill):
    """Map TP0 events to the two-rank timeline and partition each observed TTFT."""
    for r in rows:
        require(r.get("group"), "No matching complete session on both ranks")
        r["rank0_begin_ns"] = r["starts"][0]
        r["begin_ns"] = min(r["starts"])
        r["finish_ns"] = max(trace[-1] for trace in r["returns"])
        r["first_ns"] = r["token"]
        r["before_ms"] = (r["begin_ns"] - r["send_ns"]) / 1e6 - r["queue_ms"]
        r["gap_ms"] = (r["finish_ns"] - r["begin_ns"]) / 1e6 - r["store_ms"]
        r["after_ms"] = r["ttft_ms"] - (r["finish_ns"] - r["send_ns"]) / 1e6
    annotate(rows, prefill)


def subsets(rows):
    # All requests remain in the primary analysis.
    for label in ("B" if any(x["spacing"] == "B" for x in rows) else "U", "P"):
        data = [r for r in rows if r["spacing"] == label]
        yield label, "full", data
        yield label, "after_first_cycle", [r for r in data if r["index"] >= len(SIZES)]
        yield (
            label,
            "after_each_window_cycle",
            [r for r in data if r["index"] % COUNT >= len(SIZES)],
        )
        yield label, "after_first_window", [r for r in data if r["window"] > 0]


def analyze(root):
    source, cases, warm = inputs(root)
    summary = load(root / "summary.json")
    runs, outputs, previous = [], [], {}
    shapes = BATCH_SHAPES if source["study"] == "batch" else SHAPES

    def contrast(a, b):
        for (label, cut, left), (other, control, right) in zip(
            subsets(data[a]), subsets(data[b]), strict=True
        ):
            require((label, cut) == (other, control), "Different cohort")
            if cut == "full":
                outputs.append(
                    dict(base=a, test=b, spacing=label, **compare(left, right))
                )

    for i, (block, shape) in enumerate(
        zip(load(root / "order.json"), shapes, strict=True), 1
    ):
        data = {}
        for arm, name in block.items():
            path = root / name
            rows, _ = read_arrivals(
                path,
                cases,
                warm,
                arm != "direct",
                source["reference"],
                shape,
                fixed=arm == "fixed",
            )
            attach(path, cases, rows)
            prepare(rows, records(path / "prefill.jsonl.gz"))
            for label, cut, selection in subsets(rows):
                values = stats(selection)
                if cut == "full":
                    ref = summary["arms"][name]["summary"][label]
                    require(
                        ref["joint"] == values["joint"]
                        and abs(ref["ttft_ms"]["mean"] - values["ttft_ms"]) < 1e-7,
                        "Different joint read count or TTFT",
                    )
                require(
                    abs(
                        values["ttft_ms"]
                        - sum(
                            values[k + "_ms"]
                            for k in ("queue", "before", "store", "gap", "after")
                        )
                    )
                    < 1e-7,
                    "Time partition disagrees",
                )
                runs.append(
                    dict(
                        block=i,
                        run=name,
                        arm=arm,
                        shape=shape,
                        spacing=label,
                        cut=cut,
                        **values,
                    )
                )
            data[name] = rows
            tag = arm, shape
            if tag in previous:
                old, prior = previous[tag]
                data[old] = prior
                contrast(old, name)
            previous[tag] = name, rows
        for key in summary["deltas"]:
            test, base = key.split("_vs_")
            contrast(block[base], block[test])
    return runs, outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    if args.pack:
        pack(args.root, args.dest)
    else:
        runs, contrasts = analyze(args.root)
        write_csv(args.dest / "prefill.csv", runs)
        write_csv(args.dest / "prefill-outputs.csv", contrasts)
