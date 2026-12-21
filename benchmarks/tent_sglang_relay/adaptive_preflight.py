import argparse
import hashlib
import json
import os
import re
import socket
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from adaptive_load_summary import (
    RELAY_GIBS,
    RELAY_READS_48,
    expected_config as legacy_config,
)
from engine_config import PROFILE_ARMS, configuration
from evidence import inspect, routes
from long_prefix import PAGE, TIERS, candidates, choose, page_keys
from monitor import command, metrics, sample
from prefix_archive import lines, load
from prefix_summary import LAYERS, LAYER_BYTES, require, verify_page_check


PROFILE_RUNS = {arm.removeprefix("four-"): arm for arm in PROFILE_ARMS}


def expected_config(name, rank, host):
    if name not in PROFILE_RUNS:
        return legacy_config(name, rank, host)
    raw = Path(os.environ["RELAY_QUEUE_PROFILE"]).read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == os.environ["RELAY_QUEUE_PROFILE_SHA256"],
        "Offline profile differs from the frozen sweep profile",
    )
    profile = json.loads(raw)
    config = configuration(
        host, "B", rank, PROFILE_RUNS[name], 0, queue_profile=profile
    )
    require(
        0 < profile["initial_reads"][48] < 32,
        "48-page probe needs an enabled split with room to increase",
    )
    return config


def verify_queue_probe(log, rank, profile):
    base = profile["initial_reads"][48]
    pattern = re.compile(
        r"Queue GPU read: destination=(\d+), reads=(\d+), bytes=(\d+), base=(\d+), planned=(\d+),"
    )
    plans = []
    for line in log:
        if "Queue GPU read:" in line:
            match = pattern.search(line)
            require(match, "Malformed queue plan")
            destination, pages, size, initial, count = map(int, match.groups())
            require(
                (destination, pages, size, initial)
                == (rank, 48, 48 * LAYER_BYTES, base)
                and 0 <= count <= 32
                and (count == base or (plans and profile["adjust"])),
                f"Wrong queue plan on rank {rank}, layer {len(plans)}",
            )
            plans.append([count, 0])
        elif "GPU read relay: RDMA ->" in line:
            require(plans, "Admission without a queue plan")
            plans[-1][1] += 1
    require(
        len(plans) == LAYERS and all(planned == actual for planned, actual in plans),
        f"Missing layer or queue admission mismatch on rank {rank}",
    )
    return sum(planned for planned, _ in plans)


def check_layout(root, host, storage, model):
    with urlopen(
        os.environ["MASTER_ADMIN"] + "/get_segments_detail", timeout=10
    ) as response:
        segments = json.load(response)["segments"]
    original = load(root / "seed/segments.json")["segments"]
    require(
        len(segments) == 2
        and {row["segment_name"] for row in segments}
        == {row["segment_name"] for row in original}
        and {
            row["te_endpoint"].rsplit(":", 1)[0]: row["size_bytes"]
            for row in segments
            if row["status"] == "OK" and row["protocol"] == "rdma"
        }
        == {host: 32 << 30, storage: 112 << 30},
        "Expected the two original 32/112 GiB RDMA segments",
    )
    branches = candidates(root / "conversation_trace.jsonl")
    keys = {key for hashes in branches.values() for key in page_keys(hashes, model)}
    manifest = load(Path(os.environ["RELAY_KV_PLACEMENT"]))
    require(
        len(keys) == 945
        and keys == {key for key in manifest if key.endswith("_cp0_pp0_k")}
        and set((root / "seed/keys.txt").read_text().splitlines()) == set(manifest),
        "Trace and warm manifest disagree",
    )
    actual = inspect(root / "holder", keys)
    require(
        all(actual[key] == manifest[key] for key in keys)
        and {value[0].rsplit(":", 1)[0] for value in actual.values()} == {host, storage}
        and choose(branches, actual, model, storage) == load(root / "seed/cases.json"),
        "Placement changed or inputs were selected on a different snapshot",
    )


def check_receiver(folder, host, digest):
    before = load(folder / "singles-before.json")["end_ns"]
    after = load(folder / "singles-after.json")["ns"]
    rows = list(lines(folder / "singles.jsonl"))
    require(
        Counter(row["target"] for row in rows) == dict.fromkeys(TIERS, 36)
        and all(row["cached_tokens"] == PAGE * row["pages"] for row in rows),
        "Incomplete single-request warm-up",
    )
    reference = load(folder.parent / "direct4/byte-0.json")["page_sha256"]
    for rank in range(2):
        config = expected_config(folder.name, rank, host)
        header = next(lines(folder / f"reads-B-{rank}.jsonl"))
        require(
            header["tp_rank"] == header["gpu_id"] == rank
            and header["native_range_reads"] == "1"
            and header["visible"] == "2,3,0,1"
            and header["store_nics"] == ",".join(config["topology"]["rdma_whitelist"])
            and hashlib.sha256(Path(header["binding"]).read_bytes()).hexdigest()
            == digest
            and load(folder / f"B-{rank}.json") == config,
            f"Wrong serving build, rank placement or policy on rank {rank}",
        )
        check = load(folder / f"byte-{rank}.json")
        check["relay_admissions"] = routes(
            folder / f"byte-{rank}.log", 0, float("inf"), check["visible"].split(",")
        )
        if folder.name in PROFILE_RUNS:
            verify_page_check(folder.name, rank, check, reference)
            adaptive = config["policy"][0]["gpu_read_relay"]["adaptive"]
            with (folder / f"byte-{rank}.log").open(errors="replace") as log:
                planned = verify_queue_probe(log, rank, adaptive["queue_profile"])
            require(
                len(reference) == 48
                and check["relay_admissions"][f"{rank}->{rank + 2}"]["requests"]
                == planned,
                f"Incomplete 48-page queue probe on rank {rank}",
            )
        else:
            verify_page_check(folder.name, rank, check, reference, RELAY_READS_48)
        calls = Counter(
            (size, unknown)
            for start, end, size, unknown, *_ in lines(folder / f"layers-{rank}.jsonl")
            if before <= start <= end <= after
        )
        require(
            calls == {(tier * LAYER_BYTES, 0): 36 * LAYERS for tier in TIERS},
            f"Unexpected single-request remote page counts on rank {rank}",
        )


def preflight(name, phase):
    root = Path(os.environ["RELAY_ROOT"])
    host = os.environ["INFERENCE_IP"]
    digest = os.environ["RELAY_EXPECTED_SHA256"]
    ports = [int(os.environ[key]) for key in ("PORT_A", "PORT_B")]
    bandwidth = RELAY_GIBS.get(name, 12)
    require(
        os.environ.get("RELAY_ROUTE_LOG") == "0"
        and os.environ.get("RELAY_PERCENT", "0") == "0"
        and os.environ.get("CHECK_PAGES") == "48"
        and os.environ.get("MC_STORE_TENT_NATIVE_RANGE_READS", "1") == "1"
        and int(os.environ.get("RELAY_MARGIN_US", 700)) == 700
        and (
            not bandwidth
            or float(os.environ.get("RELAY_BANDWIDTH_GIBS", 12)) == bandwidth
        ),
        f"Unexpected sweep parameters for {name}",
    )
    nics = expected_config(name, 0, host)["topology"]["rdma_whitelist"]
    allowed = {
        int((root / path).read_text()) for path in ("seed/A.pid", "holder/segment.pid")
    }
    if phase == "before":
        with socket.socket() as probe:
            require(
                probe.connect_ex(("127.0.0.1", ports[1])) != 0, "B port already in use"
            )
        overlay = Path(os.environ.get("RELAY_OVERLAY", root / "overlay"))
        (binding,) = (overlay / "mooncake").glob("_store.*.so")
        require(
            hashlib.sha256(binding.read_bytes()).hexdigest() == digest,
            "Wrong B overlay",
        )
        check_layout(root, host, os.environ["STORAGE_IP"], os.environ["MODEL_PATH"])
        pids = command(
            "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"
        )
        groups = {os.getpgid(int(pid)) for pid in pids.split()}
        servers = [metrics(ports[0])]
    else:
        check_receiver(root / name, host, digest)
        allowed.add(int((root / name / "B.pid").read_text()))
        point = sample(argparse.Namespace(ports=ports, nics=nics))
        groups = {group for _, _, group in point["apps"]}
        require(len({gpu for gpu, _, _ in point["apps"]}) == 4, "Missing GPU")
        servers = point["servers"].values()
    require(groups == allowed, "Unexpected GPU process groups")
    require(
        all(
            not state["num_running_reqs"] and not state["num_queue_reqs"]
            for state in servers
        ),
        "Server not idle",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=(*RELAY_GIBS, *PROFILE_RUNS))
    parser.add_argument("phase", choices=("before", "timed"))
    args = parser.parse_args()
    preflight(args.name, args.phase)
    print(args.name, args.phase, "checks passed")
