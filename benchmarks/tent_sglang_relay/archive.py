import argparse
import gzip
import json
from pathlib import Path

from analyze import distribution


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def shards(source, destination, name):
    with source.open("rb") as stream:
        index = 0
        while line := stream.readline():
            target = destination / f"{name}-{index:03d}.jsonl.gz"
            with target.open("xb") as raw, gzip.GzipFile(
                fileobj=raw, mode="wb", mtime=0
            ) as compressed:
                compressed.write(line)
                for _ in range(1999):
                    line = stream.readline()
                    if not line:
                        break
                    compressed.write(line)
            index += 1


def archive(root, directory, label, destination, donor_run="seed"):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("directory")
    parser.add_argument("label")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--donor-run", default="seed")
    args = parser.parse_args()
    archive(args.root, args.directory, args.label, args.destination, args.donor_run)
