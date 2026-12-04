import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


def save(directory, name, data):
    (directory / name).write_text(json.dumps(data, indent=2) + "\n")


def archive(source, destination):
    destination.mkdir(parents=True, exist_ok=False)
    evidence = json.loads((source / "formal-evidence.json").read_text())
    smoke = json.loads((source / "smoke-evidence.json").read_text())
    bindings = {
        rank.pop("binding")
        for proof in (evidence, smoke)
        for rank in proof["ranks"].values()
    }
    if len(bindings) != 1:
        raise ValueError("Serving workers used different bindings")
    evidence["binding_sha256"] = hashlib.sha256(
        Path(bindings.pop()).read_bytes()
    ).hexdigest()
    evidence["smoke"] = smoke["phases"]
    config = {}
    for worker in ("A", "B"):
        policy = json.loads((source / f"{worker}.json").read_text())
        policy.pop("rpc_server_hostname")
        config[worker] = policy
    save(destination, "engine.json", config)
    save(destination, "evidence.json", evidence)
    audit = []
    for line in (source / "gpu-audit.jsonl").read_text().splitlines():
        sample = json.loads(line)
        counts = Counter(process[0] for process in sample["processes"])
        unknown = sum(not process[2] for process in sample["processes"])
        audit.append(
            dict(
                ns=sample["ns"],
                gpu_process_counts=sorted(counts.values()),
                foreign=unknown,
            )
        )
    start = evidence["phases"]["seed"]["window"]["start_ns"]
    end = evidence["phases"]["repeat"]["window"]["end_ns"]
    active = [sample for sample in audit if start <= sample["ns"] <= end]
    checkpoints = [start] + [sample["ns"] for sample in active] + [end]
    max_gap = (
        max(right - left for left, right in zip(checkpoints, checkpoints[1:])) / 1e9
    )
    save(destination, "gpu-audit.json", dict(samples=active, max_gap_s=max_gap))
    if (
        not active
        or max_gap > 15
        or any(row["foreign"] or len(row["gpu_process_counts"]) != 4 for row in active)
    ):
        raise ValueError("GPU audit detected a coverage gap or an outside process")
    data = (source / "formal.jsonl").read_bytes()
    (destination / "requests.jsonl.gz").write_bytes(gzip.compress(data, mtime=0))
    data = (source / "smoke.jsonl").read_bytes()
    (destination / "smoke.jsonl.gz").write_bytes(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    archive(args.source, args.destination)
