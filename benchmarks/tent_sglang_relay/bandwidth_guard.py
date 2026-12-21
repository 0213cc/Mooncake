"""Report overload events and compare original attempts on the same input prefix."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from analyze import read_shards, summarize_monitor
from bandwidth_backlog import analyze_window
from bandwidth_open import (
    DECODE,
    LAYERS,
    NS,
    PAGE_BYTES,
    PLAN_SHA256,
    WINDOWS,
    arrivals,
    audit_reads,
    audit_schedule,
    effect,
    load,
    records,
    require,
    verify_page_check,
)
from bandwidth_sessions import rank_sessions


def event(clock, limit):
    info = clock.get("guard")
    if limit == 40:
        require(info is None, "Unexpected threshold revision")
        # A successful original pass would have aborted on the first event.
        return dict(limit=40, overload=False, first_overload_s=None, peak=None)
    require(limit == 80 and info and info["limit"] == 80, "Missing guard revision")
    first = info["first_overload_s"]
    require(
        0 <= info["peak"] <= clock["requests"]
        and (first is None or (first >= 10 and info["peak"] > 40)),
        "Inconsistent guard telemetry",
    )
    return dict(overload=first is not None, **info)


def common_prefix(partial, full):
    """Check a contiguous input prefix, never infer latency for missing responses."""
    rows = sorted(partial, key=lambda r: r["index"])
    require(0 < len(rows) < len(full), "Expected a partial pass")
    for i, r in enumerate(rows):
        require(
            i == r["index"]
            and all(
                r[k] == full[i][k]
                for k in ("prompt", "pages", "input_sha", "offset_ns", "prompt_tokens")
            )
            and "error" not in r
            and r["first_chunk_tokens"] == 1
            and r["output_tokens"] == DECODE
            and r["finish"]["type"] == "length"
            and not r["retractions"]
            and 0 < r["ttft_ms"] <= r["e2e_ms"]
            and r["queue_s"] >= 0
            and r["send_ns"] <= r["body_sent_ns"] <= r["end_ns"],
            "Incomplete or reordered prefix",
        )
        r["queue_ms"] = 1000 * r["queue_s"]
    return rows


def summary(rows):
    ttft = mean(r["ttft_ms"] for r in rows)
    queue = mean(r["queue_ms"] for r in rows)
    return dict(
        requests=len(rows), ttft_ms=ttft, queue_ms=queue, outside_ms=ttft - queue
    )


def interrupted(root, cases, rows):
    """Account separately for active Store sessions at cancellation."""
    base = root / "interrupted-r04"
    clock = load(base / "window.json")
    require(
        clock["plan"] == PLAN_SHA256
        and clock["exception"] == "Persistent backlog"
        and clock["requests"] == len(rows)
        and clock["limit"] == 40
        and clock["last_complete_ns"] == max(r["end_ns"] for r in rows)
        and clock["start_estimated"]
        and not load(base / "serial.json"),
        "Unexpected interruption",
    )
    samples = records(base / "monitor.jsonl.gz")
    hw = summarize_monitor(samples, load(base / "groups.json"))
    require(
        hw["gpus_seen"] == 4
        and not hw["unknown_pids"]
        and not hw["donor_completed_delta"]
        and not hw["donor_running_max"]
        and not hw["donor_waiting_max"]
        and all(v > 0 for v in hw["donor_tx_bytes"]),
        "Unexpected background work or missing relay",
    )
    plan = list(arrivals())
    expected = Counter()
    for r in rows:
        expected.update(dict.fromkeys(cases[r["prompt"]]["keys"], PAGE_BYTES))
    reference = load(root / "d01/byte-0.json")["page_sha256"]
    ranks = []
    for rank in (0, 1):
        verify_page_check(
            "relay", rank, load(base / f"byte-{rank}.json"), reference, {"relay": 21}
        )
        require(
            load(base / f"config-{rank}.json")
            == load(root / f"r04/config-{rank}.json"),
            "Transport configuration changed at retry",
        )
        stream = list(read_shards(base, f"layers-{rank}"))
        ids = records(base / f"sessions-{rank}.jsonl.gz")
        first = 0
        pages = 0
        while first < len(ids) and pages * PAGE_BYTES < expected.total():
            pages += len(ids[first][1])
            first += 1
        require(pages * PAGE_BYTES == expected.total(), "Cross-boundary session")
        layers = stream[: first * LAYERS]
        sessions = [
            dict(ns=t, bytes={k: n * PAGE_BYTES for k, n in Counter(keys).items()})
            for t, keys in ids[:first]
        ]
        nbytes, _ = audit_reads(sessions, layers, expected)
        matched = rank_sessions(rows, cases, ids[:first], layers)
        require(
            nbytes == expected.total()
            and all(matched.get(i) for i in range(len(rows))),
            "Incomplete prefix reads",
        )
        extra = [k for _, keys in ids[first:] for k in keys]
        trailing = []
        trailing_prompts = []
        for request in plan[len(rows) :]:
            if len(trailing) >= len(extra):
                break
            trailing.extend(cases[request["prompt"]]["keys"])
            trailing_prompts.append(request["prompt"])
        require(Counter(extra) == Counter(trailing), "Unexpected trailing pages")
        rest = [
            dict(ns=t, bytes={k: n * PAGE_BYTES for k, n in Counter(keys).items()})
            for t, keys in ids[first:]
        ]
        audit_reads(
            rest, stream[first * LAYERS :], Counter({k: PAGE_BYTES for k in extra})
        )
        ranks.append(
            dict(
                sessions=first,
                layers=len(layers),
                bytes=nbytes,
                trailing_sessions=len(rest),
                trailing_pages=len(extra),
                trailing_prompts=trailing_prompts,
            )
        )
    windows = []
    n = 0
    for i, (seconds, rate) in enumerate(WINDOWS):
        if n >= len(rows):
            break
        end = n + seconds * rate
        require(end <= len(rows), "Interrupted inside an arrival window")
        windows.append(dict(window=i, rate=rate, **analyze_window(rows[n:end], rate)))
        n = end
    return dict(
        **summary(rows),
        overload=True,
        last_complete_s=(clock["last_complete_ns"] - clock["start_ns"]) / NS,
        receiver_peak_waiting=hw["receiver_waiting"]["max"],
        ranks=ranks,
        windows=windows,
    )


def compare(blocks, values):
    """Equal weight per restart, also report the number of entire runs."""

    def arm(a, field):
        return [values[b[a]][field] for b in blocks]

    arms = sorted(blocks[0])
    return dict(
        blocks=len(blocks),
        means={
            a: {k: mean(arm(a, k)) for k in ("ttft_ms", "queue_ms", "outside_ms")}
            for a in arms
        },
        relay_minus_direct=effect(
            [
                c - d
                for c, d in zip(
                    arm("relay", "ttft_ms"), arm("direct", "ttft_ms"), strict=True
                )
            ]
        ),
    )


def analyze(root):
    blocks = load(root / "order.json")
    require(len(blocks) == 6, "Need six complete blocks")
    original = set(blocks[0]) == {"direct", "shared", "relay"}
    values = {}
    for i, block in enumerate(blocks):
        for name in block.values():
            clock = load(root / name / "window.json")
            values[name] = event(clock, 40 if original and i < 3 else 80)
    report = dict(runs=values)
    if original:
        cases = load(root / "snapshot/prompts.json")
        trial = "interrupted-r04"
        require(
            blocks[3]["relay"] == "r04" and (root / trial).is_dir(),
            "Missing failed attempt",
        )
        full = audit_schedule(list(read_shards(root / "r04", "requests")), cases)
        partial = common_prefix(read_shards(root / trial, "requests"), full)
        report["interrupted"] = interrupted(root, cases, partial)
        prefix = {}
        for name in values:
            rows = audit_schedule(list(read_shards(root / name, "requests")), cases)
            values[name].update(summary(rows))
            prefix[name] = summary(rows[: len(partial)])
        report["first_three"] = compare(blocks[:3], values)
        report["last_three"] = compare(blocks[3:], values)
        report["all_complete"] = compare(blocks, values)
        report["retry_prefix"] = compare(blocks, prefix)
        report["r04_retry_prefix"] = prefix["r04"]
        prefix["r04"] = summary(partial)
        report["original_prefix"] = compare(blocks, prefix)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.root), indent=2, allow_nan=False))
