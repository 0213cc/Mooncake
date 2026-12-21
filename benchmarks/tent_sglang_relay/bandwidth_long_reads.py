"""Match TP2 reads for full prefixes and repeated shorter views of those prefixes."""

from bisect import bisect_right
from collections import Counter, defaultdict
from statistics import mean

from analyze import distribution, read_shards, summarize_monitor
from bandwidth_activity import activity
from bandwidth_guard import event
from bandwidth_lengths import DURATION, LENGTHS, RATES, SECONDS, audit, demand
from bandwidth_open import (
    DECODE,
    LAYERS,
    LAYER_BYTES,
    NS,
    PAGE_BYTES,
    SERIAL,
    audit_reads,
    load,
    metrics,
    records,
    require,
    verify_page_check,
)


def match(rows, cases, ids, layers):
    """The same key may be planned for a full request or a shortened request."""
    owners = {key: (c["prompt"], j) for c in cases for j, key in enumerate(c["keys"])}
    starts = defaultdict(list)
    for r in rows:
        starts[r["prompt"]].append((r["send_ns"], r["index"]))
    require(all(v == sorted(v) for v in starts.values()), "Reordered prefix reuse")
    require(len(layers) == len(ids) * LAYERS, "Wrong layer count")
    found = {}
    sizes = Counter()
    seen = set()
    labeled = defaultdict(list)
    for j, (end, keys) in enumerate(ids):
        spans = layers[j * LAYERS : (j + 1) * LAYERS]
        require(
            keys
            and len(keys) == len(set(keys))
            and all(
                a < b <= end and n == len(keys) * LAYER_BYTES and u == 0
                for a, b, n, u in spans
            ),
            "Store session does not agree with layer bytes",
        )
        members = Counter()
        for key in keys:
            prompt, p = owners[key]
            events = starts[prompt]
            place = bisect_right(events, (end, len(rows))) - 1
            require(place >= 0, "Read before the first use")
            start, i = events[place]
            require(
                start <= spans[0][0]
                and end <= rows[i]["end_ns"]
                and p < rows[i]["pages"]
                and (i, key) not in seen,
                "Page after the requested prefix, repeated or outside request",
            )
            seen.add((i, key))
            sizes[i] += PAGE_BYTES
            members[i] += 1
        tags = {rows[i]["spacing"] for i in members}
        labeled[next(iter(tags)) if len(tags) == 1 else "mixed"].extend(spans)
        complete = all(count == rows[i]["pages"] for i, count in members.items())
        info = (
            tuple(sorted(members)),
            sum(b - a for a, b, _, _ in spans) / 1e6,
            spans[0][0],
            [b for _, b, _, _ in spans],
        )
        for i in members:
            found[i] = info if complete and i not in found else None
    return found, sizes, labeled


def attach(rows, ranks):
    for r in rows:
        i = r["index"]
        x, y = (a.get(i) for a, _, _ in ranks)
        r["remote_bytes"] = sum(sizes[i] for _, sizes, _ in ranks)
        r["group"] = None
        if not x or not y or x[0] != y[0]:
            continue
        r.update(
            group=x[0],
            store_ms=max(x[1], y[1]),
            starts=(x[2], y[2]),
            returns=(x[3], y[3]),
            entry=round(r["forward_entry_s"] * NS),
            token=r["send_ns"] + round(r["ttft_ms"] * 1e6),
            read_pages=sum(rows[k]["pages"] for k in x[0]),
        )
        require(
            r["send_ns"] - 10**6 <= r["entry"] <= x[2] + 10**6
            and max(x[3][-1], y[3][-1]) <= r["token"] + 10**6,
            "Unexpected server timing",
        )


def subsets(rows):
    yield "all", rows
    for code, rate in RATES.items():
        batch = [x for x in rows if x["spacing"] == code]
        yield code, batch
        yield (
            code + "_steady",
            [
                x
                for x in batch
                if x["offset_ns"] % (NS * SECONDS) >= len(LENGTHS) * NS // rate
            ],
        )
        for n in sorted({x["pages"] for x in batch}):
            yield f"{code}{n}", [x for x in batch if x["pages"] == n]


def describe(rows):
    full = [r for r in rows if r["group"]]
    return dict(
        **metrics(rows),
        full=len(full),
        joint=sum(len(r["group"]) > 1 for r in full),
        store_ms=distribution(r["store_ms"] for r in full),
        outside_queue_ms=mean(r["ttft_ms"] - r["queue_ms"] for r in rows),
        remote_bytes=sum(r["remote_bytes"] for r in rows),
        expected_bytes=2 * PAGE_BYTES * sum(r["pages"] for r in rows),
        device_hits=sum(bool(r["cache"] and r["cache"]["device"]) for r in rows),
    )


def read(path, cases, shape, probe_reads, ref, digest, after):
    clock = load(path / "window.json")
    rows = audit(list(read_shards(path, "requests")), cases, shape)
    start, end = clock["start_ns"], clock["end_ns"]
    require(
        clock["plan"] == digest
        and clock["spacing"] == shape
        and clock["requests"] == len(rows) == 1920
        and end == max(r["end_ns"] for r in rows)
        and after < start <= min(r["send_ns"] for r in rows) < end,
        "Request plan, timing or order mismatch",
    )
    samples = records(path / "monitor.jsonl.gz")
    hw = summarize_monitor(samples, load(path / "groups.json"))
    require(
        samples[0]["end_ns"] <= start < end <= samples[-1]["ns"]
        and not hw["unknown_pids"]
        and hw["gpus_seen"] == 4
        and not any(
            hw[k]
            for k in ("donor_completed_delta", "donor_running_max", "donor_waiting_max")
        )
        and all((n > 0 if probe_reads else n == 0) for n in hw["donor_tx_bytes"])
        and samples[-1]["servers"]["B"]["num_requests_total"]
        - samples[0]["servers"]["B"]["num_requests_total"]
        == len(rows),
        "Unexpected routing, missing requests or interference",
    )
    expected = demand(rows, cases)
    counts = Counter()
    ranks = []
    streams = []
    for rank in (0, 1):
        verify_page_check(
            "relay" if probe_reads else "direct4",
            rank,
            load(path / f"byte-{rank}.json"),
            ref,
            {"relay": probe_reads, "direct4": 0},
        )
        layers = list(read_shards(path, f"layers-{rank}"))
        ids = records(path / f"sessions-{rank}.jsonl.gz")
        sessions = [
            dict(ns=t, bytes=dict.fromkeys(keys, PAGE_BYTES)) for t, keys in ids
        ]
        size, detail = audit_reads(sessions, layers, expected)
        counts.update(detail)
        result = match(rows, cases, ids, layers)
        require(
            result[1].total() == size and all(start <= t <= end for t, _ in ids),
            "Unmatched page or session time",
        )
        ranks.append(result)
        streams.append(layers)
    attach(rows, ranks)
    union = activity(streams, (start, max(end, start + DURATION * NS)))
    volumes = [union[f"rank{i}_bytes"] for i in (0, 1)]
    size = sum(volumes)
    coverage = size / (2 * expected.total())
    rx = sum(v["rx_bytes"] for v in hw["nic"].values())
    require(
        min(volumes) > 0 and 0.95 <= coverage <= 1.05 and 0.99 <= rx / size <= 1.1,
        "Unexpected read coverage or wire volume",
    )
    active = {}
    if all("mixed" not in groups for _, _, groups in ranks):
        for code in RATES:
            seq = [groups[code] for _, _, groups in ranks]
            if all(seq):
                m = activity(seq, (start, end))
                require(
                    m["rank0_bytes"] + m["rank1_bytes"]
                    == sum(r["remote_bytes"] for r in rows if r["spacing"] == code),
                    "Unattributed bytes",
                )
                active[code] = m["active_gib_s"]
    post = load(path / "serial.json")
    require(
        len(post) == SERIAL
        and all(
            r["prompt"] == i
            and r["input_sha"] == cases[i]["input_sha"]
            and r["send_ns"] > samples[-1]["end_ns"]
            and r["output_tokens"] == DECODE
            and r["finish"]["type"] == "length"
            and not r["retractions"]
            for i, r in enumerate(post)
        ),
        "Serial checks failed",
    )
    return (
        rows,
        dict(
            rank_bytes=volumes,
            coverage=coverage,
            hardware=hw,
            activity=union,
            active_gib_s=active,
            rx_over_remote=rx / size,
            donor_tx_over_remote=sum(hw["donor_tx_bytes"]) / size,
            completed_rps=len(rows) / max(DURATION, (end - start) / NS),
            drain_s=max(0, (end - start) / NS - DURATION),
            layer_calls_by_remote_pages=dict(sorted(counts.items())),
            guard=event(clock, 80),
            summary={k: describe(v) for k, v in subsets(rows)},
        ),
        end,
    )
