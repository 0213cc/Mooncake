"""Compare TP2 Store progress with the first token on matched SGLang inputs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from analyze import read_shards
from bandwidth_open import LAYERS, audit_schedule, load, records, require
from bandwidth_sessions import rank_sessions

# The host traces contain no per-layer kernel start or finish events.
# Record the later of the two Store returns, in layer order, for every member.
FIELDS = (
    "ttft",
    "queue",
    "entry_to_start",
    "start_skew",
    "entry_to_return",
    "return_skew",
    "return_to_token",
    "entry_to_token",
    "token_to_end",
)


def attach(path, cases, rows):
    timelines = []
    for rank in (0, 1):
        layers = list(read_shards(path, f"layers-{rank}"))
        sessions = records(path / f"sessions-{rank}.jsonl.gz")
        groups = rank_sessions(rows, cases, sessions, layers)
        spans = {
            layers[i][0]: [b for _, b, _, _ in layers[i : i + LAYERS]]
            for i in range(0, len(layers), LAYERS)
        }
        require(len(spans) == len(sessions), "Duplicate session start")
        timelines.append((groups, spans))
    for r in rows:
        i = r["index"]
        a, b = (g.get(i) for g, _ in timelines)
        if not a or not b or a[0] != b[0]:
            continue
        r["group"] = a[0]
        r["read_pages"] = sum(rows[k]["pages"] for k in a[0])
        r["starts"] = (a[2], b[2])
        r["returns"] = (timelines[0][1][a[2]], timelines[1][1][b[2]])
        r["entry"] = round(r["forward_entry_s"] * 1e9)
        r["token"] = r["send_ns"] + round(r["ttft_ms"] * 1e6)
        require(
            # The scheduler reports the TP0 timestamp. Keep both starts
            # for elapsed times and skew, only compare entry with TP0.
            r["send_ns"] - 10**6 <= r["entry"] <= r["starts"][0] + 10**6
            and max(a[3], b[3]) <= r["token"] + 10**6,
            "Host timing outside tolerance",
        )


def metrics(r, layer):
    x, y = (trace[layer - 1] for trace in r["returns"])
    begin, end = min(r["starts"]), max(x, y)
    return (
        r["ttft_ms"],
        r["queue_ms"],
        (begin - r["entry"]) / 1e6,
        (max(r["starts"]) - begin) / 1e6,
        (end - r["entry"]) / 1e6,
        abs(x - y) / 1e6,
        (r["token"] - end) / 1e6,
        (r["token"] - r["entry"]) / 1e6,
        r["e2e_ms"] - r["ttft_ms"],
    )


def matched(left, right):
    groups = defaultdict(list)
    for a, b in zip(left, right, strict=True):
        require(
            all(a[k] == b[k] for k in ("index", "input_sha", "offset_ns", "pages"))
            and a.get("spacing") == b.get("spacing"),
            "Mismatched input or schedule",
        )
        if a.get("group") and a["group"] == b.get("group"):
            groups[
                (a.get("spacing", "pulse"), len(a["group"]), a["read_pages"])
            ].append((a, b))
    return groups


def analyze(root):
    cases = load(root / "snapshot/prompts.json")
    contrasts = load(root / "summary.json")["deltas"]
    for i, block in enumerate(load(root / "order.json"), 1):
        runs = {}
        for name in block.values():
            path = root / name
            rows = list(read_shards(path, "requests"))
            shape = load(path / "window.json").get("spacing")
            if shape:
                from bandwidth_arrivals import audit

                audit(rows, cases, shape)
            else:
                audit_schedule(rows, cases)
            attach(path, cases, rows)
            runs[name] = rows
        for key in contrasts:
            test, base = key.split("_vs_")
            left, right = block[base], block[test]
            for (spacing, members, pages), pairs in sorted(
                matched(runs[left], runs[right]).items()
            ):
                for layer in range(1, LAYERS + 1):
                    result = dict(
                        block=i,
                        base=left,
                        test=right,
                        spacing=spacing,
                        members=members,
                        pages=pages,
                        requests=len(pairs),
                        layer=layer,
                    )
                    for side, j in (("base", 0), ("test", 1)):
                        values = zip(
                            *(metrics(pair[j], layer) for pair in pairs), strict=True
                        )
                        for field, samples in zip(FIELDS, values, strict=True):
                            result[f"{side}_{field}_ms"] = round(mean(samples), 6)
                    yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = list(analyze(args.root))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
