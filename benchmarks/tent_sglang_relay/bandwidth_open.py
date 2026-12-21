"""Open-loop SGLang replay with the frozen transfer model and remote-only prefixes."""

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
from bisect import bisect_right
from collections import Counter
from itertools import islice
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

from analyze import distribution, read_shards, summarize_monitor
from archive import shards
from bandwidth_replay import (
    ARMS,
    NIC,
    TRACE,
    anonymize,
    balanced_order,
    check_order,
    config_check,
    gate,
    sha256,
)
from e2e_formal import PLAN_SHA256 as ORIGINAL_PLAN_SHA256
from e2e_formal import frozen, replay, schedule
from e2e_pilot import audit_reads, prepare
from e2e_workload import SIZES, verify_placement, window_arrivals
from engine_config import configuration
from evidence import inspect, routes
from long_prefix import DECODE, PAGE, SUFFIX, checked_request, page_keys, snapshot
from prefix_archive import compress, lines, load, write
from prefix_summary import (
    LAYERS,
    LAYER_BYTES,
    PAGE_BYTES,
    records,
    require,
    verify_page_check,
)

NS = 10**9
# Sustained 14 req/s tripped the backlog guard in both original pilots. Keep
# the exact input sequence and run length, with short peaks and recovery gaps.
WINDOWS = (
    (60, 2),
    (60, 8),
    *(
        (dt, rate)
        for peak, pulse in ((14, 6), (16, 4), (18, 4), (20, 4))
        for dt, rate in ((30, 10), (45, 12), (30 - pulse, 10), (pulse, peak), (15, 8))
    ),
)
PLAN_SHA256 = "f6a70f13a414495d99dd27a37142704b09236f83d1e333c9a6ef71a0f561abf3"
DURATION = sum(t for t, _ in WINDOWS)
SERIAL = 12


def arrivals():
    return window_arrivals(WINDOWS)


def pulse_plan(source, dest):
    plan = frozen(source, ORIGINAL_PLAN_SHA256)
    jobs = list(arrivals())
    require(
        DURATION == 600
        and jobs[: len(SIZES)] == plan["requests"][: len(SIZES)]
        and [j["prompt"] for j in jobs] == [j["prompt"] for j in plan["requests"]],
        "Changed input order, warm-up or duration",
    )
    plan.update(windows=[dict(seconds=t, rate=r) for t, r in WINDOWS], requests=jobs)
    raw = (json.dumps(plan, separators=(",", ":")) + "\n").encode()
    require(hashlib.sha256(raw).hexdigest() == PLAN_SHA256, "Unexpected pulse plan")
    with dest.open("xb") as stream:
        stream.write(raw)


def make_order(blocks):
    require(blocks in (3, 6), "Need complete Latin squares")
    return balanced_order()[:blocks]


def segments():
    with urlopen(
        os.environ["MASTER_ADMIN"] + "/get_segments_detail", timeout=10
    ) as response:
        return json.load(response)["segments"]


def verify_segments(host, remote, warm=False):
    expected = {remote: 112 << 30}
    if not warm:
        expected[host] = 32 << 30
    current = segments()
    require(
        len(current) == len(expected)
        and {
            s["te_endpoint"].rsplit(":", 1)[0]: s["size_bytes"]
            for s in current
            if s["status"] == "OK" and s["protocol"] == "rdma"
        }
        == expected,
        "Wrong DRAM placement or capacity",
    )
    return current


def layout(root, host, storage, model):
    actual = verify_segments(host, storage)
    require(
        {r["segment_name"] for r in actual}
        == {r["segment_name"] for r in load(root / "seed/segments.json")["segments"]},
        "Store segments changed",
    )
    manifest = load(Path(os.environ["RELAY_KV_PLACEMENT"]))
    require(
        len(manifest) == sum(SIZES)
        and inspect(root / "holder", set(manifest)) == manifest,
        "Prefixes moved, disappeared or changed size",
    )
    check_donor(root, host)


def check_donor(root, host):
    for rank in (0, 1):
        cfg = load(root / f"seed/A-{rank}.json")
        header = next(lines(root / f"seed/reads-A-{rank}.jsonl"))
        require(
            cfg == configuration(host, "A", rank, "four-direct", 0)
            and header["native_range_reads"] == "1"
            and header["visible"] == "0,1"
            and header["gpu_id"] == header["tp_rank"] == rank
            and header["store_nics"] == ",".join(NIC)
            and sha256(Path(header["binding"])) == os.environ["RELAY_EXPECTED_SHA256"],
            "Donor rank, RDMA configuration or binary changed",
        )


def verify_remote(root, plan):
    """Check all replicas before the local segment can accept any writeback."""
    import time
    from mooncake import _store

    host = os.environ["INFERENCE_IP"]
    storage = os.environ["STORAGE_IP"]
    model = os.environ["MODEL_PATH"]
    verify_segments(host, storage, warm=True)
    store = _store.MooncakeDistributedStore()
    require(
        store.setup(
            host,
            "P2PHANDSHAKE",
            0,
            16 << 20,
            "rdma",
            ",".join(NIC),
            f"{host}:{os.environ['MASTER_PORT']}",
        )
        == 0,
        "Cannot inspect remote placement",
    )
    try:
        manifest = {}
        keys = [
            k
            for p in plan["prompts"]
            for k in page_keys(p["hash_ids"][: p["pages"]], model)
        ]
        for _ in range(90):
            with urlopen(
                os.environ["MASTER_ADMIN"] + "/get_all_keys", timeout=10
            ) as response:
                if set(keys) <= set(response.read().decode().splitlines()):
                    break
            time.sleep(1)
        for offset in range(0, len(keys), 128):
            group = keys[offset : offset + 128]
            observed = store.batch_get_replica_desc(group)
            for key in group:
                copies = observed[key]
                require(
                    len(copies) == 1 and copies[0].is_memory_replica(),
                    "Not one DRAM replica",
                )
                buf = copies[0].get_memory_descriptor().buffer_descriptor
                manifest[key] = [buf.transport_endpoint, buf.size]
        require(
            verify_placement(plan["prompts"], manifest, model, storage) == sum(SIZES),
            "Warm-up did not populate every prefix remotely",
        )
        write(root / "seed/remote.json", manifest)
    finally:
        store.close()


def freeze_pages(root, plan, dest):
    storage = os.environ["STORAGE_IP"]
    model = os.environ["MODEL_PATH"]
    current = verify_segments(os.environ["INFERENCE_IP"], storage)
    full = snapshot(root)
    prompts = plan["prompts"]
    require(
        verify_placement(prompts, full, model, storage) == sum(SIZES),
        "Missing remote pages",
    )
    # Archive compact integer IDs. Raw page keys, paths and trace tokens stay private.
    keys = {}
    cases = []
    for index, p in enumerate(prompts):
        ids = []
        for key in page_keys(p["hash_ids"][: p["pages"]], model):
            require(key not in keys, "Repeated prefix")
            ids.append(len(keys))
            keys[key] = len(keys)
        cases.append(
            dict(
                prompt=index,
                trace_row=p["trace_row"],
                input_sha=p["input_sha"],
                pages=p["pages"],
                keys=ids,
            )
        )
    require(len(keys) == sum(SIZES), "Incomplete key table")
    require(
        {k: full[k] for k in keys} == load(root / "seed/remote.json"),
        "Page replicas changed while mounting the local segment",
    )
    window = load(root / "seed/window.json")
    audit_warm(list(lines(root / "seed/requests.jsonl")), cases, window)
    write(root / "seed/segments.json", dict(segments=current))
    (root / "seed/keys.txt").write_text("".join(k + "\n" for k in sorted(keys)))
    write(root / "seed/page_index.json", keys)
    write(Path(os.environ["RELAY_KV_PLACEMENT"]), {k: full[k] for k in keys})
    dest.mkdir()
    write(
        dest / "setup.json",
        dict(
            plan=PLAN_SHA256,
            trace=TRACE,
            windows=WINDOWS,
            remote_pages=len(keys),
            page_bytes=PAGE_BYTES,
            frozen_after_warm=True,
            warm_mode=window.get("warm_mode", "full"),
        ),
    )
    write(dest / "prompts.json", cases)
    write(dest / "warm_window.json", window)
    compress(dest / "warm.jsonl.gz", lines(root / "seed/requests.jsonl"))


def run(root, folder, plan, warm):
    if warm:
        verify_segments(os.environ["INFERENCE_IP"], os.environ["STORAGE_IP"], warm=True)
        check_donor(root, os.environ["INFERENCE_IP"])
        with urlopen(
            os.environ["MASTER_ADMIN"] + "/get_all_keys", timeout=10
        ) as response:
            keys = response.read().decode().splitlines()
        require(
            all(
                re.fullmatch(r"sglang_mooncake_store_warmup_key[0-9a-f]{32}", k)
                for k in keys
            ),
            "Unexpected keys before warm-up",
        )
    jobs = schedule(plan)
    # Placement needs one copy of every prefix. Only the borrower is load-tested.
    if warm:
        jobs = jobs[: len(SIZES)]
    with (folder / "requests.jsonl").open("x", buffering=1) as f:
        window = asyncio.run(
            replay(int(os.environ["PORT_A" if warm else "PORT_B"]), jobs, f)
        )
    if warm:
        window["warm_mode"] = "prefix"
    write(folder / "window.json", dict(window, plan=PLAN_SHA256))


def serial(folder, plan):
    # Leave the timed pass completely untouched. Check outputs only after drain.
    port = int(os.environ["PORT_B"])
    rows = [checked_request(port, item) for item in prepare(plan["prompts"][:SERIAL])]
    write(folder / "serial.json", rows)


def session_ids(data, keys, start, end):
    for r in data:
        if not start <= r["ns"] <= end:
            continue
        require(
            r["bytes"]
            and all(
                k in keys and v > 0 and v % PAGE_BYTES == 0
                for k, v in r["bytes"].items()
            )
            and len(r["layer_ms"]) == LAYERS,
            "Empty, partial or unknown Store page in timed interval",
        )
        yield [
            r["ns"],
            [keys[k] for k, v in r["bytes"].items() for _ in range(v // PAGE_BYTES)],
        ]


def archive(root, folder, dest):
    dest.mkdir()
    keys = load(root / "seed/page_index.json")
    clock = load(folder / "window.json")
    write(dest / "window.json", clock)
    write(dest / "probe.json", load(folder / "probe.json"))
    write(dest / "serial.json", load(folder / "serial.json"))
    shards(folder / "requests.jsonl", dest, "requests")
    samples = list(lines(folder / "open-monitor.jsonl"))
    groups = [
        int(p.read_text())
        for p in (root / "seed/A.pid", root / "holder/segment.pid", folder / "B.pid")
    ]
    anonymize(samples, groups)
    write(dest / "groups.json", groups)
    compress(dest / "monitor.jsonl.gz", samples)
    start, end = clock["start_ns"], clock["end_ns"]
    for rank in (0, 1):
        cfg = load(folder / f"B-{rank}.json")
        cfg.pop("rpc_server_hostname")
        rdma = cfg["transports"]["rdma"]
        if "relay_rail_path" in rdma:
            rdma["relay_rail_path"] = "RUN/rails"
        write(dest / f"config-{rank}.json", cfg)
        check = load(folder / f"byte-{rank}.json")
        check["relay_admissions"] = routes(
            folder / f"byte-{rank}.log", 0, float("inf"), check["visible"].split(",")
        )
        write(dest / f"byte-{rank}.json", check)
        shards(folder / f"layers-{rank}.jsonl", dest, f"layers-{rank}", clock, 24000)
        data = lines(folder / f"reads-B-{rank}.jsonl")
        next(data)
        sessions = session_ids(data, keys, start, end)
        compress(dest / f"sessions-{rank}.jsonl.gz", sessions)


def audit_schedule(rows, cases, *, warm_prefix=False):
    rows.sort(key=lambda r: r["index"])
    expected = islice(arrivals(), len(SIZES)) if warm_prefix else arrivals()
    for i, (r, a) in enumerate(zip(rows, expected, strict=True)):
        case = cases[a["prompt"]]
        require(
            r["index"] == i
            and all(r[k] == a[k] for k in ("prompt", "offset_ns"))
            and r["input_sha"] == case["input_sha"]
            and r["pages"] == case["pages"] == SIZES[a["prompt"]],
            "Input or arrival mismatch",
        )
        require(
            "error" not in r
            and r["finish"]["type"] == "length"
            and r["output_tokens"] == DECODE
            and r["first_chunk_tokens"] == 1
            and r["prompt_tokens"] == r["pages"] * PAGE + SUFFIX
            and r["retractions"] == 0
            and 0 < r["ttft_ms"] <= r["e2e_ms"]
            and r["queue_s"] >= 0
            and re.fullmatch("[0-9a-f]{64}", r["output_sha"])
            and r["send_ns"] <= r["body_sent_ns"] <= r["end_ns"],
            "Request failed or was rescheduled",
        )
        r["scheduled_ttft_ms"] = r["ttft_ms"] + r["lag_ms"]
        r["queue_ms"] = 1000 * r["queue_s"]
    return rows


def audit_warm(rows, cases, clock):
    mode = clock.get("warm_mode", "full")
    require(mode in ("prefix", "full"), "Unknown prefill pass")
    rows = audit_schedule(rows, cases, warm_prefix=mode == "prefix")
    require(
        clock["plan"] == PLAN_SHA256
        and len(rows) == clock["requests"]
        and max(row["end_ns"] for row in rows) == clock["end_ns"]
        and [row["prompt"] for row in rows[: len(SIZES)]] == list(range(len(SIZES))),
        "Incomplete prefill pass",
    )
    return rows


def warm_mismatches(rows, baseline):
    # A one-pass seed gives a single reference output per prompt, not per arrival.
    key = "prompt" if len(baseline) == len(SIZES) else "index"
    return sum(row["output_sha"] != baseline[row[key]]["output_sha"] for row in rows)


def buckets(rows):
    yield "all", rows
    for pages in sorted(set(SIZES)):
        yield f"{pages}p", [r for r in rows if r["pages"] == pages]
    for rate in sorted({r["rate"] for r in rows}):
        data = [r for r in rows if r["rate"] == rate]
        yield f"r{rate}", data
        if rate in (10, 12):
            yield f"r{rate}_48p", [r for r in data if r["pages"] == 48]
    yield "r8_initial", [r for r in rows if r["window"] == 1]
    yield "r8_recovery", [r for r in rows if r["window"] > 1 and r["rate"] == 8]


def attribute_reads(rows, cases, sessions):
    """Use input identity and request lifetime to attribute cross-window reads."""
    owners = {k: case["prompt"] for case in cases for k in case["keys"]}
    starts = [[] for _ in cases]
    for row in rows:
        starts[row["prompt"]].append((row["send_ns"], row["index"]))
    require(all(group == sorted(group) for group in starts), "Reordered prefix reuse")
    counted = Counter()
    for session in sessions:
        for key, size in session["bytes"].items():
            idx = owners[key]
            where = bisect_right(starts[idx], (session["ns"], len(rows))) - 1
            require(where >= 0, "Read before request")
            index = starts[idx][where][1]
            require(
                session["ns"] <= rows[index]["end_ns"]
                and size == PAGE_BYTES
                and (index, key) not in counted,
                "Read outside request lifetime or repeated page",
            )
            counted[index, key] = size
    totals = Counter()
    for (index, _), size in counted.items():
        totals[index] += size
    return totals


def pending_samples(rows, origin):
    """Count outstanding HTTP requests at 100 ms boundaries, including drain."""
    sent = sorted(r["send_ns"] for r in rows)
    end = sorted(r["end_ns"] for r in rows)
    stop = max(origin + DURATION * NS, end[-1])
    return [
        bisect_right(sent, t) - bisect_right(end, t)
        for t in range(origin, stop + NS // 10, NS // 10)
    ]


def slices(rows, clock, layers):
    before = 0
    segments = []
    pending = pending_samples(rows, clock["start_ns"])
    base = distribution(pending[600:1200])["p95"]
    for i, (seconds, rate) in enumerate(WINDOWS):
        after = before + seconds * rate
        data = rows[before:after]
        t0 = clock["start_ns"] + data[0]["offset_ns"]
        t1 = t0 + seconds * NS
        for r in data:
            r["rate"] = rate
            r["window"] = i
        read = sum(n for _, t, n, *_ in layers if t0 <= t < t1)
        attributed = sum(r["remote_bytes"] for r in data)
        target = 2 * PAGE_BYTES * sum(r["pages"] for r in data)
        first = data[0]["offset_ns"] // (NS // 10)
        levels = pending[first : first + seconds * 10]
        recovery = None
        if rate == 8 and i > 1:
            recovery = next(
                (
                    j / 10
                    for j in range(len(levels) - 9)
                    if max(levels[j : j + 10]) <= base
                ),
                None,
            )
        complete = sum(r["end_ns"] < t1 for r in data)
        lag = distribution(r["body_lag_ms"] for r in data)
        stable = (
            rate <= 12
            and not (rate == 8 and i > 1)
            and complete / len(data) >= 0.98
            and lag["p95"] <= 10
            and 0.95 <= attributed / target <= 1.05
            and mean(levels[-50:]) - mean(levels[:50]) <= 2
        )
        segments.append(
            dict(
                window=i,
                seconds=seconds,
                rate=rate,
                requests=len(data),
                completed_in_window=complete,
                pending_end=sum(r["send_ns"] < t1 <= r["end_ns"] for r in rows),
                pending_max=max(levels),
                recovery_baseline_p95=base,
                recovery_s=recovery,
                stable=stable,
                remote_bytes=read,
                attributed_bytes=attributed,
                demand_bytes=target,
                coverage=attributed / target,
                ttft_ms=distribution(r["ttft_ms"] for r in data),
                queue_ms=distribution(r["queue_ms"] for r in data),
                body_lag_ms=lag,
            )
        )
        before = after
    require(before == len(rows), "Incomplete arrival ledger")
    return segments


def metrics(rows):
    summary = {
        k: distribution(r[k] for r in rows)
        for k in (
            "ttft_ms",
            "e2e_ms",
            "scheduled_ttft_ms",
            "queue_ms",
            "body_lag_ms",
            "tpot_ms",
        )
    }
    return dict(requests=len(rows), **summary)


def read_run(folder, cases, baseline, arm, profile, reference):
    probe = load(folder / "probe.json")
    require(
        probe["arm"] == arm and probe["profile_sha256"] == sha256(profile),
        "Wrong benchmark mode or profile",
    )
    clock = load(folder / "window.json")
    rows = audit_schedule(list(read_shards(folder, "requests")), cases)
    require(
        clock["plan"] == PLAN_SHA256
        and len(rows) == clock["requests"]
        and clock["end_ns"] == max(r["end_ns"] for r in rows),
        "Incomplete open-loop window",
    )
    start, end = clock["start_ns"], clock["end_ns"]
    samples = records(folder / "monitor.jsonl.gz")
    hardware = summarize_monitor(samples, load(folder / "groups.json"))
    require(
        samples[0]["end_ns"] <= start < end <= samples[-1]["ns"]
        and not hardware["unknown_pids"]
        and hardware["gpus_seen"] == 4
        and not hardware["donor_completed_delta"]
        and not hardware["donor_running_max"]
        and not hardware["donor_waiting_max"]
        and all(
            (x > 0 if arm == "relay" else x == 0) for x in hardware["donor_tx_bytes"]
        )
        and samples[-1]["servers"]["B"]["num_requests_total"]
        - samples[0]["servers"]["B"]["num_requests_total"]
        == len(rows),
        "Incomplete hardware sample, wrong route or unexpected server activity",
    )
    expected = Counter()
    for r in rows:
        expected.update(dict.fromkeys(cases[r["prompt"]]["keys"], PAGE_BYTES))
        r["remote_bytes"] = 0
    sizes = []
    calls = Counter()
    layers = []
    timings = []
    for rank in (0, 1):
        config_check(
            load(folder / f"config-{rank}.json"),
            rank,
            arm,
            load(profile),
            probe["depth"],
            "RUN/rails",
        )
        check = load(folder / f"byte-{rank}.json")
        verify_page_check(
            "relay" if arm == "relay" else "direct4", rank, check, reference
        )
        counts = probe["probe_reads"][rank]
        require(
            len(reference) == 48
            and len(counts) == (LAYERS if arm == "relay" else 0)
            and sum(counts)
            == sum(v["requests"] for v in check["relay_admissions"].values()),
            "Wrong routed probe",
        )
        stream = list(read_shards(folder, f"layers-{rank}"))
        sessions = [
            dict(ns=t, bytes={k: n * PAGE_BYTES for k, n in Counter(ids).items()})
            for t, ids in records(folder / f"sessions-{rank}.jsonl.gz")
        ]
        actual, detail = audit_reads(sessions, stream, expected)
        require(
            all(start <= a <= b <= end for a, b, *_ in stream)
            and all(start <= s["ns"] <= end for s in sessions),
            "Window contains out-of-range reads",
        )
        assigned = attribute_reads(rows, cases, sessions)
        require(assigned.total() == actual, "Unattributed remote read")
        for index, nbytes in assigned.items():
            rows[index]["remote_bytes"] += nbytes
        sizes.append(actual)
        layers.extend(stream)
        calls.update(detail)
        timings.append(
            {
                p: distribution(
                    (b - a) / 1000 for a, b, n, _ in stream if n == p * LAYER_BYTES
                )
                for p in sorted(detail)
            }
        )
    coverage = sum(sizes) / (2 * expected.total())
    require(
        min(sizes) > 0 and 0.95 <= coverage <= 1.05,
        "Remote bytes outside expected coverage",
    )
    segments = slices(rows, clock, layers)
    elapsed = max(DURATION, (end - start) / NS)
    receive = sum(v["rx_bytes"] for v in hardware["nic"].values())
    require(
        0.99 <= receive / sum(sizes) <= 1.1,
        "Four-port ingress disagrees with the measured remote volume",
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
        "Serial check incomplete or overlapping",
    )
    report = dict(
        rank_bytes=sizes,
        coverage=coverage,
        per_window=segments,
        completed_rps=len(rows) / elapsed,
        drain_s=elapsed - DURATION,
        hardware=hardware,
        rx_over_remote=receive / sum(sizes),
        donor_tx_over_remote=sum(hardware["donor_tx_bytes"]) / sum(sizes),
        layer_us_by_pages_and_rank=timings,
        layer_calls_by_remote_pages=dict(sorted(calls.items())),
        remote_gib_s=sum(sizes) / elapsed / 2**30,
        over_60_bytes_fraction=sum(p * n for p, n in calls.items() if p > max(SIZES))
        * LAYER_BYTES
        / sum(sizes),
        device_hits=sum(bool(r["cache"] and r["cache"]["device"]) for r in rows),
        full_cached=sum(r["cached_tokens"] == r["pages"] * PAGE for r in rows),
        full_remote=sum(r["remote_bytes"] == r["pages"] * 2 * PAGE_BYTES for r in rows),
        warm_mismatches=warm_mismatches(rows, baseline),
        summary={label: metrics(values) for label, values in buckets(rows)},
    )
    return rows, report


def effect(values):
    low = high = None
    if len(values) > 1:
        randomizer = random.Random(27183)
        dist = sorted(
            mean(randomizer.choices(values, k=len(values))) for _ in range(10000)
        )
        low, high = dist[249], dist[9749]
    return dict(
        mean_ms=mean(values),
        ci95_ms=[low, high],
        deltas_ms=values,
        faster=sum(v < 0 for v in values),
    )


def analyze(root):
    order = load(root / "order.json")
    check_order(order)
    require(
        [list(b.items()) for b in order]
        == [list(b.items()) for b in make_order(len(order))],
        "Unexpected execution order",
    )
    setup = load(root / "snapshot/setup.json")
    reference = load(root / order[0]["direct"] / "byte-0.json")["page_sha256"]
    require(
        setup["plan"] == PLAN_SHA256
        and setup["windows"] == [list(pair) for pair in WINDOWS]
        and setup["trace"] == TRACE
        and setup["remote_pages"] == sum(SIZES)
        and setup["page_bytes"] == PAGE_BYTES
        and setup["frozen_after_warm"],
        "Snapshot mismatch",
    )
    cases = load(root / "snapshot/prompts.json")
    require(
        [c["pages"] for c in cases] == list(SIZES)
        and [k for c in cases for k in c["keys"]] == list(range(sum(SIZES))),
        "Wrong prefix manifest",
    )
    clock = load(root / "snapshot/warm_window.json")
    require(
        setup.get("warm_mode", "full") == clock.get("warm_mode", "full"),
        "Mismatched prefill passes",
    )
    warm = audit_warm(records(root / "snapshot/warm.jsonl.gz"), cases, clock)
    runs = {}
    pooled = {a: [] for a in ARMS}
    diffs = {}
    mismatch = {}
    serial_mismatch = {}
    serial_reference = load(root / order[0]["direct"] / "serial.json")
    end = clock["end_ns"]
    frozen_config = None
    for block in order:
        ledger = {}
        for arm, name in block.items():
            path = root / name
            probe = load(path / "probe.json")
            clock = load(path / "window.json")
            if frozen_config is None:
                frozen_config = (probe["binding_sha256"], probe["depth"])
            require(
                frozen_config == (probe["binding_sha256"], probe["depth"])
                and end < clock["start_ns"],
                "Build, depth or schedule changed",
            )
            end = clock["end_ns"]
            rows, runs[name] = read_run(
                path, cases, warm, arm, root / "profile.json", reference
            )
            serial_mismatch[name] = sum(
                a["output_sha"] != b["output_sha"]
                for a, b in zip(
                    serial_reference, load(path / "serial.json"), strict=True
                )
            )
            ledger[arm] = rows
            pooled[arm].extend(rows)
        for base, test in (
            ("direct", "relay"),
            ("direct", "shared"),
            ("shared", "relay"),
        ):
            key = f"{test}_vs_{base}"
            mismatch.setdefault(key, []).append(
                sum(
                    a["output_sha"] != b["output_sha"]
                    for a, b in zip(ledger[base], ledger[test], strict=True)
                )
            )
            for a, b in zip(buckets(ledger[base]), buckets(ledger[test]), strict=True):
                require(
                    a[0] == b[0]
                    and all(
                        x["index"] == y["index"]
                        for x, y in zip(a[1], b[1], strict=True)
                    ),
                    "Unpaired cohort",
                )
                diffs.setdefault(key, {}).setdefault(a[0], []).append(
                    mean(
                        y["ttft_ms"] - x["ttft_ms"]
                        for x, y in zip(a[1], b[1], strict=True)
                    )
                )
    outputs = {arm: {} for arm in pooled}
    for arm, rows in pooled.items():
        for row in rows:
            outputs[arm].setdefault(row["input_sha"], set()).add(row["output_sha"])
    return dict(
        arms=runs,
        pooled={
            a: {k: metrics(v) for k, v in buckets(rows)} for a, rows in pooled.items()
        },
        deltas={
            pair: {k: effect(v) for k, v in changes.items()}
            for pair, changes in diffs.items()
        },
        output_mismatches=mismatch,
        serial_mismatches_vs_first_direct=serial_mismatch,
        multivalued_inputs={
            a: sum(len(v) > 1 for v in out.values()) for a, out in outputs.items()
        },
        inputs_with_new_outputs_vs_direct={
            a: sum(bool(v - outputs["direct"][k]) for k, v in out.items())
            for a, out in outputs.items()
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "phase",
        choices=[
            "plan",
            "order",
            "warm",
            "remote",
            "freeze",
            "before",
            "probe",
            "time",
            "after",
            "serial",
            "pack",
            "analyze",
        ],
    )
    cli.add_argument("output", type=Path)
    cli.add_argument("--name")
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--blocks", type=int, choices=(3, 6), default=6)
    opts = cli.parse_args()
    dest = opts.output
    if opts.phase == "plan":
        pulse_plan(Path("original-plan.json"), dest)
        return
    if opts.phase == "analyze":
        print(json.dumps(analyze(dest), separators=(",", ":"), allow_nan=False))
        return
    if opts.phase == "order":
        with (dest / "order.json").open("x") as f:
            print(json.dumps(make_order(opts.blocks), indent=2), file=f)
        return
    root = Path(os.environ["RELAY_ROOT"])
    plan = frozen(root / "plan.json", PLAN_SHA256)
    require(sha256(root / "conversation_trace.jsonl") == TRACE, "Changed trace")
    if opts.phase not in ("warm", "remote", "freeze"):
        order = load(dest / "order.json")
        check_order(order)
        require(
            any(b.get(opts.arm) == opts.name and opts.name for b in order),
            "Unknown arm or run",
        )
    folder = root / (opts.name or "seed")
    if opts.phase == "warm":
        run(root, folder, plan, True)
    elif opts.phase == "remote":
        verify_remote(root, plan)
    elif opts.phase == "freeze":
        freeze_pages(root, plan, dest / "snapshot")
    elif opts.phase == "time":
        run(root, folder, plan, False)
    elif opts.phase == "serial":
        serial(folder, plan)
    elif opts.phase == "pack":
        archive(root, folder, dest / opts.name)
        cases = load(dest / "snapshot/prompts.json")
        warm = audit_warm(
            records(dest / "snapshot/warm.jsonl.gz"),
            cases,
            load(dest / "snapshot/warm_window.json"),
        )
        reference = load(root / "reference.json")
        _, report = read_run(
            dest / opts.name,
            cases,
            warm,
            opts.arm,
            dest / "profile.json",
            reference,
        )
        print(
            opts.name,
            report["summary"]["all"]["ttft_ms"],
            report["donor_tx_over_remote"],
        )
    else:
        gate(root, folder, opts.arm, opts.phase, layout)


if __name__ == "__main__":
    main()
