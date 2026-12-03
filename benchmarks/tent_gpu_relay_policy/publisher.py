import argparse
import json
import time
from pathlib import Path

from mooncake import _store


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def publish():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("host")
    parser.add_argument("master")
    parser.add_argument("devices")
    args = parser.parse_args()
    store = _store.MooncakeDistributedStore()
    require(
        store.setup(
            args.host,
            "P2PHANDSHAKE",
            64 << 20,
            16 << 20,
            "rdma",
            args.devices,
            args.master,
        )
        == 0,
        "Store setup failed",
    )
    created = []
    try:
        replicas = _store.ReplicateConfig()
        replicas.preferred_segments = [store.get_hostname()]
        objects = []
        for size in (1 << 20, (9 << 20) + 123):
            key = f"{args.directory.name}-{size}"
            require(store.is_exist(key) == 0, "expected an unused benchmark key")
            pattern = bytes((index * 37 + size) % 251 for index in range(251))
            payload = (pattern * ((size + 250) // 251))[:size]
            require(store.put(key, payload, replicas) == 0, "Store put failed")
            created.append(key)
            descriptors = store.get_replica_desc(key)
            require(
                len(descriptors) == 1 and descriptors[0].is_memory_replica(),
                "expected one DRAM replica",
            )
            desc = descriptors[0].get_memory_descriptor().buffer_descriptor
            require(
                desc.transport_endpoint.startswith(args.host + ":")
                and desc.size == size,
                "unexpected replica location or size",
            )
            objects.append(
                dict(
                    key=key,
                    size=size,
                    address=desc.buffer_address,
                    endpoint=desc.transport_endpoint,
                )
            )
        (args.directory / "objects.tmp").write_text(json.dumps(objects))
        (args.directory / "objects.tmp").replace(args.directory / "objects.json")
        until = time.monotonic() + 3600
        while time.monotonic() < until and not (args.directory / "stop").exists():
            time.sleep(0.5)
    finally:
        try:
            removals = [store.remove(key) for key in created]
            require(
                all(code == 0 for code in removals), "failed to remove benchmark keys"
            )
            if created:
                require(
                    store.batch_is_exist(created) == [0] * len(created),
                    "benchmark keys still present",
                )
            print("verified removal of", len(created), "keys", flush=True)
        finally:
            store.close()


if __name__ == "__main__":
    publish()
