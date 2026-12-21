import argparse
import asyncio
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from analyze import distribution
from e2e_workload import build_plan, verify_placement
from engine_config import configuration
from evidence import inspect
from long_prefix import DECODE, PAGE, SUFFIX, encode, page_keys, snapshot
from monitor import command, nic_bytes
from prefix_summary import LAYERS, LAYER_BYTES, PAGE_BYTES, require
from relay_load_summary import read_jsonl
from replay import run_async


CORPUS = 24


def check_setup(root, warm, receiver="direct4", arm="four-direct", profile=None):
    host = os.environ["INFERENCE_IP"]
    capacities = {os.environ["STORAGE_IP"]: 112 << 30}
    groups = set()
    if not warm:
        capacities[host] = 32 << 30
        groups.add(int((root / "holder/segment.pid").read_text()))
    with urlopen(
        os.environ["MASTER_ADMIN"] + "/get_segments_detail", timeout=10
    ) as response:
        segments = json.load(response)["segments"]
    require(
        len(segments) == len(capacities)
        and {
            row["te_endpoint"].rsplit(":", 1)[0]: row["size_bytes"]
            for row in segments
            if row["protocol"] == "rdma" and row["status"] == "OK"
        }
        == capacities,
        "Unexpected DRAM placement or capacity",
    )
    bindings = set()
    for side, directory in (("A", root / "donor"), ("B", root / receiver)):
        groups.add(int((directory / f"{side}.pid").read_text()))
        for rank in range(2):
            config = configuration(
                host,
                side,
                rank,
                arm if side == "B" else "four-direct",
                0,
                queue_profile=profile if side == "B" else None,
            )
            with (directory / f"reads-{side}-{rank}.jsonl").open() as stream:
                header = json.loads(next(stream))
            require(
                json.loads((directory / f"{side}-{rank}.json").read_text()) == config
                and header["native_range_reads"] == "1"
                and header["tp_rank"] == header["gpu_id"] == rank
                and header["visible"] == ("0,1" if side == "A" else "2,3,0,1")
                and header["store_nics"]
                == ",".join(config["topology"]["rdma_whitelist"]),
                f"Unexpected {side} rank {rank} configuration",
            )
            if side == "B":
                bindings.add(header["binding"])
    (binding,) = bindings
    digest = hashlib.sha256(Path(binding).read_bytes()).hexdigest()
    require(digest == os.environ["RELAY_EXPECTED_SHA256"], "Wrong receiver binary")
    apps = command(
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"
    )
    devices = set()
    for line in apps.splitlines():
        device, pid = line.split(", ")
        devices.add(device)
        require(os.getpgid(int(pid)) in groups, "Unexpected GPU process")
    require(len(devices) == 4, "Missing GPU")
    return dict(segments=segments, receiver_sha256=digest, gpu_apps=apps.splitlines())


def prepare(prompts):
    items = []
    for index, prompt in enumerate(prompts):
        pages = prompt["pages"]
        body, digest = encode(prompt["hash_ids"], pages)
        require(digest == prompt["input_sha"], "Input changed since warm-up")
        items.append((body, dict(prompt=index, pages=pages, input_sha=digest)))
    return items


def window_stats(rows, start_ns, rate):
    limit = start_ns + round(len(rows) * 1e9 / rate)
    successes = [row for row in rows if "error" not in row]
    require(successes, "No complete response")
    for row in successes:
        require(
            row["prompt_tokens"] == row["pages"] * PAGE + SUFFIX
            and row["output_tokens"] == DECODE,
            "Unexpected prompt or output length",
        )
    drain = max(0, max(row["end_ns"] for row in rows) - limit)
    midpoint = (start_ns + limit) // 2
    return dict(
        rate=rate,
        requests=len(rows),
        errors=len(rows) - len(successes),
        completed_rps=len(successes) * 1e9 / (limit + drain - start_ns),
        drain_ms=drain / 1e6,
        pending_mid=sum(row["send_ns"] < midpoint <= row["end_ns"] for row in rows),
        pending_end=sum(row["send_ns"] < limit <= row["end_ns"] for row in rows),
        ttft_ms=distribution(row["ttft_ms"] for row in successes),
        queue_ms=distribution(row["queue_s"] * 1000 for row in successes),
        body_lag_ms=distribution(row["body_lag_ms"] for row in successes),
        device_hits=sum(
            bool(row["cache"] and row["cache"]["device"]) for row in successes
        ),
    )


def receive_bytes():
    return {
        f"mlx5_{port}": nic_bytes(f"mlx5_{port}")["PortRcvData"] for port in range(4, 8)
    }


def audit_reads(sessions, layers, expected):
    actual = Counter()
    calls = Counter()
    require(len(layers) == LAYERS * len(sessions), "Incomplete layer trace")
    for index, session in enumerate(sessions):
        sizes = session["bytes"]
        require(
            all(size > 0 and size % PAGE_BYTES == 0 for size in sizes.values()),
            "Partial page",
        )
        actual.update(sizes)
        pages = sum(sizes.values()) // PAGE_BYTES
        batch = layers[index * LAYERS : (index + 1) * LAYERS]
        require(
            all(row[2:] == [pages * LAYER_BYTES, 0] for row in batch)
            and batch[-1][1] <= session["ns"],
            "Layer bytes and remote Store session disagree",
        )
        calls[pages] += LAYERS
    require(not actual - expected, "Unplanned or duplicate page read")
    return actual.total(), calls


def report(directory, label, prompts, model, reference):
    window = json.loads((directory / f"{label}-window.json").read_text())
    rows = read_jsonl(directory / f"{label}.jsonl")
    start, end = window["start_ns"], window["end_ns"]
    require(
        sorted(row["index"] for row in rows) == list(range(window["requests"])),
        "Incomplete ledger",
    )
    keys = [page_keys(case["hash_ids"][: case["pages"]], model) for case in prompts]
    expected = Counter()
    for row in rows:
        index = row["index"] % len(prompts)
        require(
            row["prompt"] == index
            and row["input_sha"] == prompts[index]["input_sha"]
            and row["pages"] == prompts[index]["pages"],
            "Wrong prompt order",
        )
        expected.update(dict.fromkeys(keys[index], PAGE_BYTES))
    stats = window_stats(rows, start, window["rate"])
    calls = Counter()
    sizes = []
    for rank in range(2):
        sessions = read_jsonl(directory / f"reads-B-{rank}.jsonl")[1:]
        layers = read_jsonl(directory / f"layers-{rank}.jsonl")
        size, counts = audit_reads(
            [row for row in sessions if start <= row["ns"] <= end],
            [row for row in layers if start <= row[0] <= row[1] <= end],
            expected,
        )
        sizes.append(size)
        calls.update(counts)
    oversized = sum(pages * count for pages, count in calls.items() if pages > 48)
    stats.update(
        rank_bytes=sizes,
        remote_coverage=sum(sizes) / (2 * expected.total()),
        remote_gib_s=sum(sizes) * stats["completed_rps"] / len(rows) / 2**30,
        over_48_byte_fraction=oversized * LAYER_BYTES / sum(sizes)
        if sum(sizes)
        else None,
        output_mismatches_by_prompt=Counter(
            row["prompt"]
            for row in rows
            if "error" not in row and row["output_sha"] != reference[row["input_sha"]]
        ),
        rx_bytes=window["rx_bytes"],
        layer_calls_by_pages=dict(sorted(calls.items())),
    )
    return stats


def send(directory, label, port, items, rate, rounds):
    import aiohttp

    schedule = [
        (index / rate, DECODE, body, dict(metadata, index=index))
        for index, (body, metadata) in enumerate(items * rounds)
    ]
    before = receive_bytes()
    with (directory / f"{label}.jsonl").open("x", buffering=1) as output:
        origin = time.monotonic() + 0.1
        start_ns = time.time_ns() + round((origin - time.monotonic()) * 1e9)
        rows = asyncio.run(run_async(port, schedule, origin, output))
    after = receive_bytes()
    window = dict(
        start_ns=start_ns,
        end_ns=max(row["end_ns"] for row in rows),
        rate=rate,
        requests=len(rows),
        client=aiohttp.__version__,
        rx_bytes={nic: after[nic] - value for nic, value in before.items()},
    )
    (directory / f"{label}-window.json").write_text(json.dumps(window) + "\n")
    stats = window_stats(rows, start_ns, rate)
    print(label, json.dumps(stats), flush=True)
    require(not stats["errors"], "Incomplete requests; stop the sweep")
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Short open-loop SGLang capacity probe"
    )
    parser.add_argument("phase", choices=["warm", "probe", "report"])
    parser.add_argument("--root", type=Path, default=os.getenv("RELAY_ROOT", "."))
    parser.add_argument(
        "--rates", type=int, nargs="+", default=[6, 8, 10, 12, 14, 16, 18, 20]
    )
    args = parser.parse_args()
    root = args.root
    seed = root / "seed"
    cases = seed / "prompts.json"
    if args.phase == "warm":
        setup = check_setup(root, warm=True)
        (seed / "setup.json").write_text(json.dumps(setup))
        prompts = build_plan(root / "conversation_trace.jsonl")["prompts"][:CORPUS]
        with cases.open("x") as output:
            json.dump(prompts, output)
        send(seed, "warm", int(os.environ["PORT_A"]), prepare(prompts), 2, 1)
        return

    require(
        len(set(args.rates)) == len(args.rates) and min(args.rates) > 0, "Invalid rates"
    )
    prompts = json.loads(cases.read_text())
    warm = read_jsonl(seed / "warm.jsonl")
    reference = {
        row["input_sha"]: row["output_sha"] for row in warm if "error" not in row
    }
    require(
        len(warm) == len(reference) == len(prompts) == CORPUS
        and set(reference) == {case["input_sha"] for case in prompts},
        "Warm ledger and prompt set differ",
    )
    directory = root / "direct4"
    if args.phase == "report":
        metadata = json.loads((seed / "metadata.json").read_text())
        placement = json.loads((root / "holder/warmed-placement.json").read_text())
        require(
            placement == json.loads((root / "holder/final-placement.json").read_text()),
            "Replica placement changed during the sweep",
        )
        verify_placement(prompts, placement, metadata["model"], metadata["storage"])
        windows = sorted(
            directory.glob("*-window.json"),
            key=lambda path: json.loads(path.read_text())["start_ns"],
        )
        results = {}
        for path in windows:
            label = path.name.removesuffix("-window.json")
            results[label] = report(
                directory, label, prompts, metadata["model"], reference
            )
        print(json.dumps(results, indent=2))
        return
    items = prepare(prompts)
    setup = check_setup(root, warm=False)
    manifest = Path(os.environ["RELAY_KV_PLACEMENT"])
    model = os.environ["MODEL_PATH"]
    storage = os.environ["STORAGE_IP"]
    placement = snapshot(root)
    pages = verify_placement(prompts, placement, model, storage)
    print(f"Verified {pages} remote pages", flush=True)
    port = int(os.environ["PORT_B"])
    if not manifest.exists():
        (seed / "metadata.json").write_text(
            json.dumps(dict(model=model, storage=storage, **setup))
        )
        manifest.write_text(json.dumps(placement))
        send(directory, "prime", port, items, 4, 1)
    require(json.loads(manifest.read_text()) == placement, "Warm snapshot changed")
    prime = report(directory, "prime", prompts, model, reference)
    require(prime["remote_coverage"] >= 0.95, "Insufficient remote coverage")
    for rate in args.rates:
        stats = send(directory, f"r{rate}", port, items, rate, 2)
        if stats["drain_ms"] > 6000 or stats["body_lag_ms"]["p95"] > 10:
            break
    actual = inspect(root / "holder", set(placement))
    (root / "holder/final-placement.json").write_text(json.dumps(actual))
    require(actual == placement, "Placement changed")
    final = check_setup(root, warm=False)
    (directory / "after.json").write_text(json.dumps(final))


if __name__ == "__main__":
    main()
