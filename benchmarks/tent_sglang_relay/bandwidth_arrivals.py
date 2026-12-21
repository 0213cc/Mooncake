"""Compare fixed-rate arrivals by planned timing and HTTP submission mode."""

from collections import Counter
from statistics import mean

from analyze import distribution, read_shards, summarize_monitor
from bandwidth_open import (
    DECODE,
    NS,
    PAGE,
    PAGE_BYTES,
    PLAN_SHA256,
    SERIAL,
    SIZES,
    SUFFIX,
    attribute_reads,
    audit_reads,
    load,
    metrics,
    records,
    require,
    verify_page_check,
    warm_mismatches,
)
from bandwidth_sessions import rank_sessions

WINDOW = 60
RATE = 8
COUNT = WINDOW * RATE
SHAPES = ("UPPU", "PUUP", "UPPU", "PUUP", "PUUP", "UPPU")
BATCH_SHAPES = ("PBBP",) * 3 + ("BPPB",) * 3


def offsets(shape):
    require(shape in SHAPES + BATCH_SHAPES, "Unknown spacing")
    for w, label in enumerate(shape):
        for i in range(COUNT):
            j = i if label == "U" else 2 * (i // 2)
            yield dict(
                index=w * COUNT + i,
                prompt=i % len(SIZES),
                window=w,
                spacing=label,
                offset_ns=w * WINDOW * NS + j * NS // RATE,
            )


def jobs(original, shape):
    for expected in offsets(shape):
        _, length, body, labels = original[expected["index"]]
        require(labels["prompt"] == expected["prompt"], "Changed prompt sequence")
        yield (
            expected["offset_ns"] / NS,
            length,
            body,
            dict(labels, **expected),
        )


def audit(rows, cases, shape):
    rows.sort(key=lambda r: r["index"])
    for r, keys in zip(rows, offsets(shape), strict=True):
        c = cases[keys["prompt"]]
        require(
            all(r[k] == v for k, v in keys.items())
            and r["input_sha"] == c["input_sha"]
            and r["pages"] == c["pages"] == SIZES[r["prompt"]]
            and r["prompt_tokens"] == r["pages"] * PAGE + SUFFIX
            and "error" not in r
            and r["finish"]["type"] == "length"
            and r["output_tokens"] == DECODE
            and r["first_chunk_tokens"] == 1
            and r["retractions"] == 0
            and len(r["output_sha"]) == 64
            and 0 < r["ttft_ms"] <= r["e2e_ms"]
            and r["queue_s"] >= 0
            and r["send_ns"] <= r["body_sent_ns"] <= r["end_ns"],
            "Unexpected arrival, unsuccessful request or invalid clock",
        )
        r.update(
            queue_ms=1000 * r["queue_s"],
            scheduled_ttft_ms=r["ttft_ms"] + r["lag_ms"],
            remote_bytes=0,
        )
    return rows


def subsets(rows):
    yield "all", rows
    control = "B" if any(r["spacing"] == "B" for r in rows) else "U"
    for group in (control, "P"):
        yield group, [r for r in rows if r["spacing"] == group]
    for i in range(4):
        yield f"window_{i}", [r for r in rows if r["window"] == i]


def describe(rows):
    full = [r for r in rows if r["group"]]
    paired = [r for r in full if r["group"] == (r["index"] & ~1, r["index"] | 1)]
    first = [r for r in rows if r["index"] % 2 == 0]
    second = [r for r in rows if r["index"] % 2]
    separation = distribution(
        abs(a["send_ns"] - b["send_ns"]) / 1e6
        for a, b in zip(first, second, strict=True)
    )
    return dict(
        **metrics(rows),
        full=len(full),
        joint=sum(len(r["group"]) > 1 for r in full),
        intended_pair=len(paired),
        send_separation_ms=separation,
        store_ms=distribution(r["store_ms"] for r in full),
        outside_queue_ms=mean(r["ttft_ms"] - r["queue_ms"] for r in rows),
        remote_bytes=sum(r["remote_bytes"] for r in rows),
        device_hits=sum(bool(r["cache"] and r["cache"]["device"]) for r in rows),
    )


def read_arrivals(folder, cases, baseline, relay, reference, shape, *, fixed=False):
    require(not fixed or (relay and shape in BATCH_SHAPES), "Unexpected fixed control")
    rows = audit(list(read_shards(folder, "requests")), cases, shape)
    clock = load(folder / "window.json")
    start, end = clock["start_ns"], clock["end_ns"]
    require(
        clock["plan"] == PLAN_SHA256
        and clock["spacing"] == shape
        and clock["requests"] == len(rows)
        and end == max(r["end_ns"] for r in rows)
        and start <= min(r["send_ns"] for r in rows)
        and end > start,
        "Window does not cover arrivals",
    )
    samples = records(folder / "monitor.jsonl.gz")
    hw = summarize_monitor(samples, load(folder / "groups.json"))
    require(
        samples[0]["end_ns"] <= start < end <= samples[-1]["ns"]
        and not hw["unknown_pids"]
        and hw["gpus_seen"] == 4
        and not hw["donor_completed_delta"]
        and not hw["donor_running_max"]
        and not hw["donor_waiting_max"]
        and all((v > 0 if relay else v == 0) for v in hw["donor_tx_bytes"])
        and samples[-1]["servers"]["B"]["num_requests_total"]
        - samples[0]["servers"]["B"]["num_requests_total"]
        == len(rows),
        "Unexpected server activity, bad route or partial monitoring",
    )
    demand = Counter()
    for r in rows:
        demand.update(dict.fromkeys(cases[r["prompt"]]["keys"], PAGE_BYTES))
    ranks, sizes = [], []
    layer_counts = Counter()
    for rank in (0, 1):
        verify_page_check(
            "relay" if relay else "direct4",
            rank,
            load(folder / f"byte-{rank}.json"),
            reference,
            {"relay": 18 if fixed else 21, "direct4": 0},
        )
        layers = list(read_shards(folder, f"layers-{rank}"))
        ids = records(folder / f"sessions-{rank}.jsonl.gz")
        sessions = [
            dict(ns=t, bytes={k: n * PAGE_BYTES for k, n in Counter(keys).items()})
            for t, keys in ids
        ]
        require(
            all(start <= a <= b <= end for a, b, *_ in layers)
            and all(start <= t <= end for t, _ in ids),
            "Misaligned range reads",
        )
        size, counts = audit_reads(sessions, layers, demand)
        layer_counts.update(counts)
        sizes.append(size)
        attributed = attribute_reads(rows, cases, sessions)
        require(size == attributed.total(), "Unattributed bytes")
        for i, n in attributed.items():
            rows[i]["remote_bytes"] += n
        ranks.append(rank_sessions(rows, cases, ids, layers))
    for r in rows:
        x, y = (rank.get(r["index"]) for rank in ranks)
        r["group"] = None
        if x and y and x[0] == y[0]:
            r.update(group=x[0], store_ms=max(x[1], y[1]))
    coverage = sum(sizes) / (2 * demand.total())
    rx = sum(t["rx_bytes"] for t in hw["nic"].values())
    require(
        min(sizes) > 0 and 0.95 <= coverage <= 1.05 and 0.99 <= rx / sum(sizes) <= 1.1,
        "Unexpected remote bytes",
    )
    post = load(folder / "serial.json")
    require(
        len(post) == SERIAL
        and all(
            r["prompt"] == i
            and r["input_sha"] == cases[i]["input_sha"]
            and r["send_ns"] > samples[-1]["end_ns"]
            and r["output_tokens"] == DECODE
            and r["finish"]["type"] == "length"
            and r["retractions"] == 0
            for i, r in enumerate(post)
        ),
        "Wrong serial control",
    )
    return rows, dict(
        rank_bytes=sizes,
        coverage=coverage,
        hardware=hw,
        rx_over_remote=rx / sum(sizes),
        donor_tx_over_remote=sum(hw["donor_tx_bytes"]) / sum(sizes),
        completed_rps=len(rows) / max(WINDOW * 4, (end - start) / NS),
        drain_s=max(0, (end - start) / NS - WINDOW * 4),
        layer_calls_by_remote_pages=dict(sorted(layer_counts.items())),
        warm_mismatches=warm_mismatches(rows, baseline),
        summary={k: describe(s) for k, s in subsets(rows)},
    )
