import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def inspect(holder, keys):
    pending = holder / "inspect.tmp"
    request = holder / "inspect.json"
    pending.write_text(json.dumps(sorted(keys)))
    pending.replace(request)
    deadline = time.monotonic() + 90
    while request.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out reading replica descriptors")
        time.sleep(0.25)
    placements = json.loads((holder / "placements.json").read_text())
    if set(placements) != keys:
        raise ValueError("Incomplete replica manifest")
    return placements


def routes(log, begin, end, visible):
    pattern = re.compile(
        r"I(\d{8} \d\d:\d\d:\d\d\.\d+) .*?GPU read relay: RDMA -> cuda:(\d+) -> NVLink -> cuda:(\d+), bytes=(\d+)"
    )
    counts = defaultdict(Counter)
    with log.open(errors="replace") as stream:
        for line in stream:
            match = pattern.search(line)
            if match:
                stamp = datetime.strptime(match[1], "%Y%m%d %H:%M:%S.%f").replace(
                    tzinfo=timezone.utc
                )
                if begin <= stamp.timestamp() * 1e9 <= end:
                    pair = f"{visible[int(match[2])]}->{visible[int(match[3])]}"
                    counts[pair]["bytes"] += int(match[4])
                    counts[pair]["requests"] += 1
    return counts


def collect(args):
    window = json.loads((args.directory / f"{args.label}-window.json").read_text())
    start, end = window["start_ns"], window["end_ns"]
    side = window["instance"]
    records = []
    headers = {}
    keys = set()
    for rank in range(2):
        with (args.directory / f"reads-{side}-{rank}.jsonl").open() as stream:
            header = json.loads(next(stream))
            if header["tp_rank"] != rank or header["gpu_id"] != rank:
                raise ValueError(f"Unexpected rank placement {header}")
            headers[rank] = header
            for line in stream:
                row = json.loads(line)
                if start <= row["ns"] <= end:
                    records.append((rank, row))
                    keys.update(row["bytes"])
    placements = inspect(args.holder, keys)
    seeded_keys = set((args.holder.parent / "seed/keys.txt").read_text().splitlines())
    totals = defaultdict(Counter)
    seconds = Counter()
    layer_ms = defaultdict(list)
    for rank, record in records:
        second = (record["ns"] - start) // 1_000_000_000
        layer_ms[rank].extend(record["layer_ms"])
        for key, count in record["bytes"].items():
            host = placements[key][0].rsplit(":", 1)[0]
            if host == args.remote_ip:
                totals[rank]["remote_bytes"] += count
                seconds[second] += count
                if key not in seeded_keys:
                    totals[rank]["remote_bytes_from_unseeded_keys"] += count
            else:
                totals[rank]["local_bytes"] += count
    visible = headers[0]["visible"].split(",")
    if visible != (list("01") if side == "A" else list("2301")):
        raise ValueError(f"Unexpected visible GPUs {visible}")
    bindings = {rank["binding"] for rank in headers.values()}
    if len(bindings) != 1 or len({rank["visible"] for rank in headers.values()}) != 1:
        raise ValueError("Serving ranks differ in binding or visibility")
    digest = hashlib.sha256()
    with Path(bindings.pop()).open("rb") as binding:
        for chunk in iter(lambda: binding.read(1 << 20), b""):
            digest.update(chunk)
    for rank in headers.values():
        del rank["binding"]
    return dict(
        window=window,
        ranks=headers,
        binding_sha256=digest.hexdigest(),
        rank_bytes=totals,
        layer_ms=layer_ms,
        remote_bytes_per_second=seconds,
        measured_proxy_admissions=routes(
            args.directory / f"{side}.log", start, end, visible
        )
        if args.route_log
        else None,
        unique_keys=len(keys),
        unseeded_keys=len(keys - seeded_keys),
        late_remote={
            key: placements[key][0].rsplit(":", 1)[0] == args.remote_ip
            for key in keys - seeded_keys
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("holder", type=Path)
    parser.add_argument("remote_ip")
    parser.add_argument("label")
    parser.add_argument("--route-log", action="store_true")
    args = parser.parse_args()
    print(json.dumps(collect(args), separators=(",", ":")))
