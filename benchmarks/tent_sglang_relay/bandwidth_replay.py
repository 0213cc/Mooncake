"""Audit and compare four-NIC TENT policies in paired SGLang runs."""

import argparse
import hashlib
import json
import math
import os
import random
import re
import socket
from collections import Counter
from pathlib import Path
from statistics import mean

from adaptive_load_summary import load_arm
from adaptive_preflight import check_layout
from analyze import distribution
from archive import archive
from evidence import inspect, routes
from long_prefix import TIERS, PAGE
from monitor import sample
from prefix_archive import (
    archive as archive_snapshot,
    archive_reads,
    compress,
    load,
    lines,
    write,
)
from prefix_summary import (
    LAYERS,
    LAYER_BYTES,
    measure,
    compare,
    records,
    require,
    verify_page_check,
)

TRACE = "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df"
NIC = [f"mlx5_{i}" for i in range(4, 8)]
ARMS = ("direct", "shared", "relay")
TRANSPORT_ERROR = re.compile(
    r"Cannot share RDMA rail|relay disabled|failover attempt|retrying.*RDMA"
    r"|Detected error WQE|Rail paused:|fallback device selection for slice"
    r"|Endpoint failed|transport retry counter exceeded",
    re.I,
)


def check_transport(stream):
    for line in stream:
        require(not TRANSPORT_ERROR.search(line), "Failed routing or retry")


def balanced_order():
    """Every arm occupies every position twice, with D/C order alternating."""
    names = {arm[0]: arm for arm in ARMS}
    # Two Latin squares in reverse directions. The first run is the independent
    # non-relayed content reference for all subsequent byte probes.
    return [
        {names[s]: f"{s}{i:02d}" for s in order}
        for i, order in enumerate(("drs", "rsd", "sdr", "rds", "dsr", "srd"), 1)
    ]


def check_order(order):
    require(order and next(iter(order[0]), None) == "direct", "Direct must run first")
    seen = set()
    for block in order:
        require(
            {"direct", "relay"} <= set(block) <= set(ARMS)
            and set(block) == set(order[0]),
            "Incomplete block",
        )
        for name in block.values():
            require(
                re.fullmatch("[a-z][a-z0-9_-]+", name) and name not in seen,
                "Invalid or repeated run",
            )
            seen.add(name)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plans(log, rank, enabled, pages=48):
    """Verify every isolated ranged-read probe, including zero allocations."""
    split = re.compile(
        r"Bandwidth GPU read: destination=(\d+), via=(\d+), reads=(\d+), "
        r"bytes=(\d+).*?planned_bytes=(\d+), .*limited=(\d+)"
    )
    counts = []
    for line in log:
        if "Bandwidth GPU read:" in line:
            m = split.search(line)
            require(m and enabled, "Unexpected plan or unavailable route")
            dest, via, reads, size, relay, limited = map(int, m.groups())
            require(
                (dest, via, reads, size, limited)
                == (rank, rank + 2, pages, pages * LAYER_BYTES, 0)
                and 0 <= relay <= size
                and relay % LAYER_BYTES == 0,
                "Wrong target, size, or quota",
            )
            counts.append([relay // LAYER_BYTES, 0])
        if "GPU read relay: RDMA ->" in line:
            require(
                counts
                and f"cuda:{rank+2} -> NVLink -> cuda:{rank}, bytes={LAYER_BYTES},"
                in line,
                "Unexpected hop",
            )
            counts[-1][1] += 1
    require(
        len(counts) == (LAYERS if enabled else 0) and all(a == b for a, b in counts),
        "Incomplete plan or fallback",
    )
    return [a for a, _ in counts]


def config_check(config, rank, arm, profile, depth, rails):
    rdma = config["transports"]["rdma"]
    require(
        arm in ARMS
        and config["topology"]["rdma_whitelist"] == NIC
        and rdma["enable"]
        and rdma["enable_smart_scheduling"]
        and rdma.get("relay_rail_path") == (None if arm == "direct" else rails)
        and config["transports"]["nvlink"]["enable"]
        and config["staging"]
        == dict(chunk_count=128, relay_depth=depth, relay_metrics=False)
        and not config["enable_runtime_queue"]
        and not config["use_legacy_transport_selection"],
        "Wrong engine configuration",
    )
    selected, default = config["policy"]
    require(
        selected
        == dict(
            name="bandwidth-read",
            segment_type="memory",
            same_machine=False,
            local_memory="cuda",
            remote_memory="cpu",
            gpu_read_relay=dict(
                relay_enabled=arm == "relay",
                destination=rank,
                via=rank + 2,
                ingress_nic=NIC[rank],
                adaptive=dict(bandwidth=profile),
            ),
        )
        and default == dict(name="memory_default", segment_type="memory"),
        "Wrong policy, depth, ingress or split parameters",
    )


def gate(root, folder, arm, phase, layout=check_layout):
    env = os.environ
    host = env["INFERENCE_IP"]
    digest = env["RELAY_EXPECTED_SHA256"]
    profile = Path(env["RELAY_BANDWIDTH_PROFILE"])
    depth = int(env["RELAY_DEPTH"])
    (binding,) = (Path(env["RELAY_OVERLAY"]) / "mooncake").glob("_store.*.so")
    require(
        sha256(profile) == env["RELAY_PROFILE_SHA256"]
        and sha256(binding) == digest
        and sha256(root / "conversation_trace.jsonl") == TRACE,
        "Changed profile, Store library or input trace",
    )
    ports = [int(env[k]) for k in ("PORT_A", "PORT_B")]
    allowed = {
        int((root / key).read_text()) for key in ("seed/A.pid", "holder/segment.pid")
    }
    layout(root, host, env["STORAGE_IP"], env["MODEL_PATH"])
    if phase == "before":
        with socket.socket() as sock:
            require(sock.connect_ex(("127.0.0.1", ports[1])) != 0, "B port in use")
    else:
        allowed.add(int((folder / "B.pid").read_text()))
    snapshot = sample(
        argparse.Namespace(ports=ports[:1] if phase == "before" else ports, nics=NIC)
    )
    require(
        {group for _, _, group in snapshot["apps"]} <= allowed
        and all(
            not v["num_running_reqs"] and not v["num_queue_reqs"]
            for v in snapshot["servers"].values()
        ),
        "Unexpected GPU job or server load",
    )
    if phase == "before":
        return
    require(len({gpu for gpu, _, _ in snapshot["apps"]}) == 4, "GPU missing")
    if phase == "after":
        with (folder / "B.log").open(errors="replace") as stream:
            check_transport(stream)
        return
    if phase == "probe":
        probe(root, folder, arm, profile, depth, binding, digest)
        return
    prep = list(lines(folder / "singles.jsonl"))
    require(
        Counter(r["target"] for r in prep) == dict.fromkeys(TIERS, 36)
        and all(r["cached_tokens"] == PAGE * r["pages"] for r in prep),
        "Missing cache hits",
    )
    before = load(folder / "singles-before.json")["end_ns"]
    after = load(folder / "singles-after.json")["ns"]
    probe(root, folder, arm, profile, depth, binding, digest)
    for rank in (0, 1):
        counts = Counter(
            (n, u)
            for a, b, n, u, *_ in lines(folder / f"layers-{rank}.jsonl")
            if before <= a <= b <= after
        )
        require(
            counts == {(n * LAYER_BYTES, 0): 36 * LAYERS for n in TIERS},
            "Single-request bytes differ",
        )


def probe(root, folder, arm, profile, depth, binding, digest):
    probes = []
    reference = root / "reference.json"
    for rank in (0, 1):
        config = load(folder / f"B-{rank}.json")
        config_check(config, rank, arm, load(profile), depth, str(folder / "rails"))
        header = next(lines(folder / f"reads-B-{rank}.jsonl"))
        require(
            header["tp_rank"] == header["gpu_id"] == rank
            and header["native_range_reads"] == "1"
            and header["visible"] == "2,3,0,1"
            and header["store_nics"] == ",".join(NIC)
            and Path(header["binding"]).resolve() == binding.resolve(),
            "Wrong rank, native read mode or library",
        )
        check = load(folder / f"byte-{rank}.json")
        if not reference.exists():
            require(arm == "direct", "Run the direct reference first")
            write(reference, check["page_sha256"])
        log = folder / f"byte-{rank}.log"
        with log.open(errors="replace") as stream:
            check_transport(stream)
        check["relay_admissions"] = routes(
            log, 0, float("inf"), check["visible"].split(",")
        )
        verify_page_check(
            "relay" if arm == "relay" else "direct4", rank, check, load(reference)
        )
        with log.open(errors="replace") as stream:
            probes.append(plans(stream, rank, arm == "relay"))
    write(
        folder / "probe.json",
        dict(
            arm=arm,
            depth=depth,
            profile_sha256=sha256(profile),
            binding_sha256=digest,
            probe_reads=probes,
        ),
    )


def pack(root, name, archive_root):
    dst = archive_root / name
    archive(root, name, "pairs", dst)
    isolated = dst / "isolated"
    isolated.mkdir()
    archive_reads(root, root / name, isolated, "isolated")
    probe = load(root / name / "probe.json")
    write(dst / "probe.json", probe)
    config = load(dst / "config.json")
    for rank, cfg in config.items():
        saved = isolated / f"rank-{rank}.json"
        header = load(saved)
        require(header["config"] == cfg, "Inconsistent isolated/continuous runs")
        rdma = cfg["transports"]["rdma"]
        if "relay_rail_path" in rdma:
            rdma["relay_rail_path"] = "RUN/rails"
        header["config"] = cfg
        write(saved, header)
    write(dst / "config.json", config)
    # Preserve process membership without exporting actual UUIDs or PIDs.
    require(
        len(list(dst.glob("monitor-*.jsonl.gz"))) == 1, "Unexpected monitoring duration"
    )
    samples = list(records(dst / "monitor-000.jsonl.gz"))
    groups = load(dst / "groups.json")
    anonymize(samples, groups)
    write(dst / "groups.json", groups)
    tmp = dst / "monitor.gz"
    compress(tmp, samples)
    tmp.replace(dst / "monitor-000.jsonl.gz")
    # Re-run the same checks offline.
    _, _, info = load_arm(dst)
    print(
        name,
        info["requests"]["metrics"]["ttft_ms"],
        info["donor_tx_over_remote"],
        flush=True,
    )


def anonymize(samples, groups):
    ids = {pid: i + 1 for i, pid in enumerate(groups)}
    gpus = {}
    for row in samples:
        for app in row["apps"]:
            gpu, pid, group = app
            app[:] = [
                gpus.setdefault(gpu, len(gpus)),
                ids.setdefault(pid, len(ids) + 1),
                ids.setdefault(group, len(ids) + 1),
            ]
    groups[:] = [ids[g] for g in groups]


def compare_window(baseline, trial):
    d, dc, _ = baseline
    t, tc, _ = trial
    for a, b in zip(d, t, strict=True):
        require(
            all(
                a[k] == b[k]
                for k in ("batch_id", "trace_row", "target", "pages", "input_sha")
            )
            and math.isclose(
                a["scheduled_s"], b["scheduled_s"], rel_tol=0, abs_tol=1e-8
            ),
            "Unmatched schedule",
        )
    out = {}
    for tier in (None, *TIERS):
        pair = [(a, b) for a, b in zip(d, t) if tier is None or a["target"] == tier]
        matched = [
            key
            for key in sorted(dc.keys() & tc.keys())
            if tier is None or dc[key][0] == tier
        ]
        require(matched, "No full common batch")
        entry = dict(
            requests=len(pair),
            matched_batches=len(matched),
            mean_delta_ms=mean(b["ttft_ms"] - a["ttft_ms"] for a, b in pair),
            output_hash_mismatches=sum(
                a["output_sha"] != b["output_sha"] for a, b in pair
            ),
        )
        for i, (kind, ledger) in enumerate([("baseline", dc), ("trial", tc)]):
            entry[kind] = dict(
                ttft_ms=distribution(p[i]["ttft_ms"] for p in pair),
                scheduled_ttft_ms=distribution(p[i]["scheduled_ttft_ms"] for p in pair),
                e2e_ms=distribution(p[i]["e2e_ms"] for p in pair),
                matched_ttft_ms=distribution(
                    y for key in matched for y in ledger[key][1]
                ),
                matched_store_ms=distribution(ledger[key][2] for key in matched),
            )
        out[str(2 * tier) if tier else "all"] = entry
    return out


def block_effects(contrasts):
    """Resample whole, paired serving restarts. Requests are not replicates."""
    effects = {}
    for arm in sorted({c["arm"] for c in contrasts}):
        pairs = [c["results"] for c in contrasts if c["arm"] == arm]
        tiers = {}
        for tier in ("all", *map(str, (2 * t for t in TIERS))):
            results = [pair[tier] for pair in pairs]
            changes = {}
            for metric in (
                "ttft_ms",
                "scheduled_ttft_ms",
                "e2e_ms",
                "matched_ttft_ms",
                "matched_store_ms",
            ):
                for field in ("mean", "p50", "p95", "p99"):
                    absolute = []
                    relative = []
                    for pair in results:
                        d = pair["baseline"][metric][field]
                        t = pair["trial"][metric][field]
                        require(d > 0 and t > 0, "Nonpositive duration")
                        absolute.append(t - d)
                        relative.append(100 * (t / d - 1))
                    changes[f"{metric}_{field}"] = dict(
                        delta_ms=absolute,
                        average_delta_ms=mean(absolute),
                        average_change_pct=mean(relative),
                        faster_blocks=sum(delta < 0 for delta in absolute),
                    )
            deltas = [r["mean_delta_ms"] for r in results]
            ci = None
            if len(deltas) >= 2:
                rng = random.Random(27183)
                boot = sorted(
                    mean(rng.choices(deltas, k=len(deltas))) for _ in range(10000)
                )
                ci = [boot[249], boot[9749]]
            tiers[tier] = dict(
                blocks=len(results),
                mean_ttft_delta_ms=mean(deltas),
                paired_block_bootstrap_95_ms=ci,
                changes=changes,
            )
        effects[arm] = tiers
    return effects


def analyze(root):
    order = load(root / "order.json")
    check_order(order)
    profile = root / "profile.json"
    setup = load(root / "snapshot/setup.json")
    remote = dict(records(root / "snapshot/placement.jsonl.gz"))
    cases = {
        (r["trace_row"], r["target"]): r
        for r in records(root / "snapshot/cases.jsonl.gz")
    }
    require(
        setup["trace_sha256"] == TRACE
        and setup["final_placement_checked"]
        and len(remote) == setup["warmed_pages"] == 945
        and len(cases) == 36
        and all(
            sum(remote[k] for k in c["keys"]) == c["target"] for c in cases.values()
        ),
        "Layout changed",
    )
    reference = None
    binding = None
    depth = None
    arms, contrasts = {}, []
    reports = {}
    outputs = {}
    end = 0
    for block in order:
        runs = {}
        isolated = {}
        for arm, name in block.items():
            path = root / name
            info = load(path / "probe.json")
            if binding is None:
                binding = info["binding_sha256"]
                depth = info["depth"]
            require(
                info["arm"] == arm
                and info["depth"] == depth
                and info["profile_sha256"] == sha256(profile)
                and info["binding_sha256"] == binding,
                "Build or profile changed",
            )
            for rank in (0, 1):
                header = load(path / "isolated" / f"rank-{rank}.json")
                require(
                    header["serving"]["binding_sha256"] == binding
                    and header["config"] == load(path / "config.json")[str(rank)],
                    "Isolated pairs must use the same serving process",
                )
                config_check(
                    load(path / "config.json")[str(rank)],
                    rank,
                    arm,
                    load(profile),
                    info["depth"],
                    "RUN/rails",
                )
                check = load(path / f"byte-{rank}.json")
                if reference is None:
                    reference = check["page_sha256"]
                verify_page_check(
                    "relay" if arm == "relay" else "direct4", rank, check, reference
                )
                counts = info["probe_reads"][rank]
                require(
                    len(reference) == 48
                    and len(counts) == (LAYERS if arm == "relay" else 0)
                    and sum(counts)
                    == sum(x["requests"] for x in check["relay_admissions"].values()),
                    "Inconsistent probe",
                )
            replay = load(path / "evidence.json")
            require(
                end < replay["window"]["start_ns"]
                and replay["binding_sha256"] == binding,
                "Overlapping run or wrong binding",
            )
            end = replay["window"]["end_ns"]
            rows, batches, report = load_arm(path)
            start = replay["window"]["start_ns"]
            for row in rows:
                row["scheduled_ttft_ms"] = (
                    row["ttft_ms"]
                    + (row["send_ns"] - start) / 1e6
                    - 1000 * row["scheduled_s"]
                )
            require(
                all(
                    cases[r["trace_row"], r["target"]]["input_sha"] == r["input_sha"]
                    for r in rows
                ),
                "Wrong inputs",
            )
            require(
                all(
                    (v > 0 if arm == "relay" else v == 0)
                    for v in report["hardware"]["donor_tx_bytes"]
                ),
                "Wrong physical path",
            )
            report["remote_bytes"] = report["queue_overlap"]["remote_bytes"]
            stats, isolated[arm] = measure(path / "isolated", cases, remote, True)
            require(
                all(
                    (v > 0 if arm == "relay" else v == 0)
                    for v in stats["donor_tx_bytes"]
                ),
                "Wrong isolated route",
            )
            report["isolated"] = stats
            reports[name] = report
            runs[arm] = (rows, batches, report)
            arms.setdefault(arm, []).extend(rows)
            per_input = outputs.setdefault(arm, {})
            for r in rows:
                per_input.setdefault(r["input_sha"], set()).add(r["output_sha"])
        pairs = [("direct", "relay")]
        if "shared" in runs:
            pairs += [("direct", "shared"), ("shared", "relay")]
        for base, arm in pairs:
            contrasts.append(
                dict(
                    baseline=block[base],
                    trial=block[arm],
                    arm=arm if base == "direct" else "relay_vs_shared",
                    isolated={
                        str(2 * t): compare(isolated[base], isolated[arm], t, True)
                        for t in TIERS
                    },
                    results=compare_window(runs[base], runs[arm]),
                )
            )
    pooled = {}
    for arm, rows in arms.items():
        pooled[arm] = {
            "requests": len(rows),
            "input_count": len(outputs[arm]),
            "multiple_outputs": sum(len(v) > 1 for v in outputs[arm].values()),
            "inputs_with_new_outputs_vs_direct": sum(
                bool(v - outputs["direct"][k]) for k, v in outputs[arm].items()
            ),
        }
        for tier in (None, *TIERS):
            part = [r for r in rows if tier is None or r["target"] == tier]
            pooled[arm][str(2 * tier) if tier else "all"] = {
                k: distribution(r[k] for r in part)
                for k in (
                    "ttft_ms",
                    "scheduled_ttft_ms",
                    "e2e_ms",
                    "queue_s",
                    "tpot_ms",
                )
            }
    return dict(
        arms=reports, paired=contrasts, pooled=pooled, blocks=block_effects(contrasts)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=(
            "order",
            "schedule",
            "before",
            "timed",
            "after",
            "pack",
            "snapshot",
            "analyze",
        ),
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--run")
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.phase == "order":
        with (args.output / "order.json").open("x") as stream:
            print(json.dumps(balanced_order(), indent=2), file=stream)
        return
    if args.phase == "schedule":
        order = load(args.output / "order.json")
        check_order(order)
        for block in order:
            for arm, name in block.items():
                print(arm, name)
        return
    if args.phase == "analyze":
        print(json.dumps(analyze(args.output), indent=2, allow_nan=False))
        return
    root = Path(os.environ["RELAY_ROOT"])
    if args.phase == "snapshot":
        manifest = load(Path(os.environ["RELAY_KV_PLACEMENT"]))
        keys = {k for k in manifest if k.endswith("_cp0_pp0_k")}
        write(root / "holder/final-placement.json", inspect(root / "holder", keys))
        archive_snapshot(root, args.output / "snapshot", "pairs", [], False)
    elif args.phase == "pack":
        pack(root, args.run, args.output)
    else:
        gate(root, root / args.run, args.arm, args.phase)


if __name__ == "__main__":
    main()
