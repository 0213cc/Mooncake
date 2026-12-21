import argparse
import gzip
import json
from itertools import islice
from pathlib import Path

from analyze import distribution
from evidence import routes


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def shards(source, destination, name, window=None, chunk=2000):
    with source.open("rb") as stream:

        def selected():
            for line in stream:
                if window is not None:
                    start, end, *_ = json.loads(line)
                    if not window["start_ns"] <= start <= end <= window["end_ns"]:
                        continue
                yield line

        records = selected()
        index = 0
        for line in records:
            target = destination / f"{name}-{index:03d}.jsonl.gz"
            with target.open("xb") as raw, gzip.GzipFile(
                fileobj=raw, mode="wb", mtime=0
            ) as compressed:
                compressed.write(line)
                compressed.writelines(islice(records, chunk - 1))
            index += 1


def archive(root, directory, label, destination, donor_run="seed", idle_receiver=None):
    source = root / directory
    destination.mkdir(parents=True, exist_ok=False)
    evidence = json.loads((source / f"{label}-evidence.json").read_text())
    evidence["layer_ms_by_rank"] = {
        rank: distribution(values) for rank, values in evidence.pop("layer_ms").items()
    }
    save(destination / "evidence.json", evidence)
    shards(source / f"{label}.jsonl", destination, "requests")
    side = evidence["window"]["instance"]
    config = {}
    for rank in range(2):
        policy = json.loads((source / f"{side}-{rank}.json").read_text())
        policy.pop("rpc_server_hostname")
        config[rank] = policy
    save(destination / "config.json", config)
    if side == "A" and idle_receiver:
        participants = [
            source / "A.pid",
            root / idle_receiver / "B.pid",
            root / "holder/segment.pid",
        ]
        save(
            destination / "groups.json",
            [int(file.read_text()) for file in participants],
        )
        shards(source / f"{label}-monitor.jsonl", destination, "monitor")
    if side == "B":
        groups = [
            int((root / pid).read_text())
            for pid in (
                f"{donor_run}/A.pid",
                f"{directory}/B.pid",
                "holder/segment.pid",
            )
        ]
        save(destination / "groups.json", groups)
        shards(source / f"{label}-monitor.jsonl", destination, "monitor")
        capacity = source / f"{label}-capacity.json"
        if capacity.is_file():
            save(destination / "capacity.json", json.loads(capacity.read_text()))
        if capacity.is_file() or label == "pairs":
            for rank in range(2):
                shards(
                    source / f"layers-{rank}.jsonl",
                    destination,
                    f"layers-{rank}",
                    evidence["window"],
                    24000,
                )
                check = source / f"byte-{rank}.json"
                if check.exists():
                    content = json.loads(check.read_text())
                    log = check.with_suffix(".log")
                    if log.exists():
                        content["relay_admissions"] = routes(
                            log, 0, float("inf"), content["visible"].split(",")
                        )
                    save(destination / check.name, content)
            if (source / "serial.jsonl").exists():
                shards(source / "serial.jsonl", destination, "serial")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("directory")
    parser.add_argument("label")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--donor-run", default="seed")
    parser.add_argument("--idle-receiver")
    args = parser.parse_args()
    archive(
        args.root,
        args.directory,
        args.label,
        args.destination,
        args.donor_run,
        args.idle_receiver,
    )
