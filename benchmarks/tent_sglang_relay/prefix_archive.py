import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

from evidence import routes
from long_prefix import candidates, page_keys


def load(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def compress(path, rows):
    with path.open("xb") as raw, gzip.GzipFile(
        filename="", fileobj=raw, mode="wb", mtime=0
    ) as stream:
        for row in rows:
            stream.write((json.dumps(row, separators=(",", ":")) + "\n").encode())


def digest(key):
    return key.removesuffix("_cp0_pp0_k").rsplit("_", 1)[1]


def archive(root, destination, phase, arms, interrupted):
    destination.mkdir(parents=True)
    seed = root / "seed"
    branches = candidates(root / "conversation_trace.jsonl")
    remote_host = os.environ["STORAGE_IP"]
    manifest = load(root / "holder/warmed-placement.json")
    final = {} if interrupted else load(root / "holder/final-placement.json")
    pages = {
        key: value for key, value in manifest.items() if key.endswith("_cp0_pp0_k")
    }
    if not interrupted and any(final.get(key) != value for key, value in pages.items()):
        raise ValueError("Warmed page moved or disappeared")
    warm = list(lines(seed / "warm.jsonl"))
    exact = {
        (row["trace_row"], row["target"]): row
        for row in warm
        if row["phase"] == "exact"
    }
    cases = load(seed / "cases.json")
    for case in cases:
        index = case["trace_row"]
        reference = exact[index, case["target"]]
        case.update(
            input_sha=reference["input_sha"],
            warm_output_sha=reference["output_sha"],
            keys=[
                digest(key)
                for key in page_keys(branches[index], os.environ["MODEL_PATH"])[
                    : case["pages"]
                ]
            ],
        )
    compress(destination / "cases.jsonl.gz", cases)
    compress(destination / "warm.jsonl.gz", warm)
    compress(
        destination / "placement.jsonl.gz",
        (
            [digest(key), value[0].rsplit(":", 1)[0] == remote_host]
            for key, value in sorted(pages.items())
        ),
    )
    segments = load(seed / "segments.json")["segments"]
    setup = dict(
        trace_sha256=hashlib.sha256(
            (root / "conversation_trace.jsonl").read_bytes()
        ).hexdigest(),
        segments=[
            dict(
                remote=row["te_endpoint"].rsplit(":", 1)[0] == remote_host,
                bytes=row["size_bytes"],
                protocol=row["protocol"],
            )
            for row in segments
        ],
        warmed_pages=len(pages),
        final_placement_checked=not interrupted,
        page_bytes=27 * 589824,
    )
    if (seed / "paused-processes.txt").is_file():
        setup.update(
            background_before=(seed / "before-pause.csv").read_text().splitlines(),
            background_paused=(seed / "after-pause.csv").read_text().splitlines(),
        )
    write(destination / "setup.json", setup)
    for arm in arms:
        folder = destination / arm
        folder.mkdir()
        for rank in range(2):
            check = root / arm / f"byte-{rank}.json"
            byte = load(check)
            byte["relay_admissions"] = routes(
                check.with_suffix(".log"), 0, float("inf"), byte["visible"].split(",")
            )
            write(folder / check.name, byte)
        separate = root / (arm + "-pairs")
        source = separate if phase == "pairs" and separate.is_dir() else root / arm
        archive_reads(root, source, folder, phase)


def archive_reads(root, source, target, phase):
    before = load(source / f"{phase}-before.json")
    after = load(source / f"{phase}-after.json")
    for snap in (before, after):
        apps = snap.pop("apps")
        known_groups = {
            int((root / "seed/A.pid").read_text()),
            int((source / "B.pid").read_text()),
        }
        stopped = root / "seed/paused-processes.txt"
        if stopped.is_file():
            known_groups.update(
                int(line.split()[0]) for line in stopped.read_text().splitlines()
            )
        holder = int((root / "holder/segment.pid").read_text())
        snap["unexpected_gpu_processes"] = sum(
            pid != holder and group not in known_groups for _, pid, group in apps
        )
    write(target / "counters.json", dict(before=before, after=after))
    compress(target / "requests.jsonl.gz", lines(source / f"{phase}.jsonl"))
    for rank in range(2):
        config = load(source / f"B-{rank}.json")
        config.pop("rpc_server_hostname")
        session_rows = lines(source / f"reads-B-{rank}.jsonl")
        header = next(session_rows)
        header["binding_sha256"] = hashlib.sha256(
            Path(header.pop("binding")).read_bytes()
        ).hexdigest()
        write(target / f"rank-{rank}.json", dict(config=config, serving=header))
        sessions = (
            dict(
                ns=row["ns"],
                bytes={digest(key): size for key, size in row["bytes"].items()},
            )
            for row in session_rows
            if before["end_ns"] <= row["ns"] <= after["ns"]
        )
        compress(target / f"sessions-{rank}.jsonl.gz", sessions)
        layers = (
            row
            for row in lines(source / f"layers-{rank}.jsonl")
            if before["end_ns"] <= row[0] <= row[1] <= after["ns"]
        )
        compress(target / f"layers-{rank}.jsonl.gz", layers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("phase", choices=("singles", "pairs"))
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=("direct4", "relay25", "relay50", "adaptive"),
        default=("direct4", "relay25", "relay50"),
    )
    parser.add_argument("--interrupted", action="store_true")
    args = parser.parse_args()
    archive(
        Path(os.environ["RELAY_ROOT"]),
        args.destination,
        args.phase,
        args.arms,
        args.interrupted,
    )
