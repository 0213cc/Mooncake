import argparse
import json
import time
from pathlib import Path

from mooncake import _store


def inspect_keys(store, directory):
    request = directory / "inspect.json"
    if not request.exists():
        return
    keys = json.loads(request.read_text())
    placements = {}
    for offset in range(0, len(keys), 128):
        replicas = store.batch_get_replica_desc(keys[offset : offset + 128])
        for key, descriptors in replicas.items():
            if len(descriptors) != 1 or not descriptors[0].is_memory_replica():
                raise ValueError(f"Expected one DRAM replica for {key}")
            buffer = descriptors[0].get_memory_descriptor().buffer_descriptor
            placements[key] = [buffer.transport_endpoint, buffer.size]
    if set(keys) != set(placements):
        raise ValueError(f"Found {len(placements)} of {len(keys)} keys")
    pending = directory / "placements.tmp"
    pending.write_text(json.dumps(placements))
    pending.replace(directory / "placements.json")
    request.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("host")
    parser.add_argument("master")
    parser.add_argument("devices")
    parser.add_argument("capacity_mib", type=int)
    args = parser.parse_args()
    store = _store.MooncakeDistributedStore()
    result = store.setup(
        args.host,
        "P2PHANDSHAKE",
        args.capacity_mib << 20,
        16 << 20,
        "rdma",
        args.devices,
        args.master,
    )
    if result:
        raise RuntimeError(f"Store setup failed with {result}")
    try:
        (args.directory / "segment.ready").write_text(store.get_hostname())
        while not (args.directory / "segment.stop").exists():
            inspect_keys(store, args.directory)
            time.sleep(0.5)
    finally:
        store.close()
