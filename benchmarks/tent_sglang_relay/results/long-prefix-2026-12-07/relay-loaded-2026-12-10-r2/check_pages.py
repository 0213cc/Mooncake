import argparse
import ctypes
import hashlib
import json
import os
import random
from pathlib import Path

import torch
from mooncake import _store


def remote_pages(args):
    placements = json.loads(args.placements.read_text())
    if args.from_warmed_manifest:
        keys = sorted(
            key
            for key, (endpoint, size) in placements.items()
            if size == 27 * 589824 and endpoint.rsplit(":", 1)[0] == args.storage_host
        )
        chosen = random.Random(27183).sample(keys, args.pages)
        return chosen, {key: placements[key] for key in chosen}
    window = json.loads((args.source / f"{args.label}-window.json").read_text())
    keys = set()
    with (args.source / "reads-B-0.jsonl").open() as stream:
        next(stream)
        for line in stream:
            record = json.loads(line)
            if window["start_ns"] <= record["ns"] <= window["end_ns"]:
                for key, count in record["bytes"].items():
                    endpoint, size = placements[key]
                    if count > 0 and endpoint.rsplit(":", 1)[0] == args.storage_host:
                        keys.add(key)
    chosen = random.Random(27183).sample(sorted(keys), args.pages)
    return chosen, {key: placements[key] for key in chosen}


def check(args, store):
    keys, expected = remote_pages(args)
    descriptors = store.batch_get_replica_desc(keys)
    for key in keys:
        replicas = descriptors[key]
        if len(replicas) != 1 or not replicas[0].is_memory_replica():
            raise ValueError("Expected one DRAM replica per KV page")
        desc = replicas[0].get_memory_descriptor().buffer_descriptor
        if [desc.transport_endpoint, desc.size] != expected[key]:
            raise ValueError("KV replica changed since the timed read")
    layer_size = 589824
    page_size = 27 * layer_size
    if any(size != page_size for _, size in expected.values()):
        raise ValueError("Unexpected DeepSeek KV page size")
    reference = [store.get(key) for key in keys]
    if any(len(page) != page_size for page in reference):
        raise ValueError("Incomplete whole-object reference read")
    torch.cuda.set_device(args.rank)
    gpu = torch.full(
        (len(keys), page_size), 0xA5, dtype=torch.uint8, device=f"cuda:{args.rank}"
    )
    torch.cuda.synchronize()
    if store.register_buffer(gpu.data_ptr(), gpu.numel()) != 0:
        raise RuntimeError("Could not register GPU destination")
    sizes = [[layer_size] for _ in keys]
    try:
        if store.batch_get_session_start(keys) != [0] * len(keys):
            raise RuntimeError("Could not start ranged reads")
        try:
            for offset in range(0, page_size, layer_size):
                pointers = [[row.data_ptr() + offset] for row in gpu]
                offsets = [[offset] for _ in keys]
                result = store.batch_get_into_multi_buffer_ranges(
                    keys, pointers, sizes, offsets
                )
                if result != [layer_size] * len(keys):
                    raise RuntimeError(f"Incomplete ranged read at {offset}: {result}")
        finally:
            if store.batch_get_session_end(keys) != 0:
                raise RuntimeError("Could not end ranged reads")
        for row, page in zip(gpu, reference, strict=True):
            if row.cpu().numpy().tobytes() != page:
                raise ValueError("GPU bytes differ from the whole-object read")
    finally:
        if store.unregister_buffer(gpu.data_ptr()) != 0:
            raise RuntimeError("Could not release the GPU destination")
    return {
        "visible": os.environ["CUDA_VISIBLE_DEVICES"],
        "destination_gpu": os.environ["CUDA_VISIBLE_DEVICES"].split(",")[args.rank],
        "layer_bytes": layer_size,
        "checked_bytes": len(keys) * page_size,
        "page_sha256": {
            hashlib.sha256(key.encode()).hexdigest(): hashlib.sha256(page).hexdigest()
            for key, page in zip(keys, reference, strict=True)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("placements", type=Path)
    parser.add_argument("storage_host")
    parser.add_argument("rank", type=int, choices=(0, 1))
    parser.add_argument("--label", default="route")
    parser.add_argument("--pages", type=int, default=8)
    parser.add_argument("--from-warmed-manifest", action="store_true")
    args = parser.parse_args()
    set_level = ctypes.CDLL("libglog.so.2")._ZN6google12SetVLOGLevelEPKci
    set_level.argtypes = [ctypes.c_char_p, ctypes.c_int]
    set_level(b"proxy_manager", 1)
    store = _store.MooncakeDistributedStore()
    if store.setup(
        os.environ["INFERENCE_IP"],
        "P2PHANDSHAKE",
        0,
        64 << 20,
        "rdma",
        os.environ["MOONCAKE_DEVICE"],
        os.environ["MOONCAKE_MASTER"],
    ):
        raise RuntimeError("Could not connect to the experiment Store")
    try:
        print(json.dumps(check(args, store), indent=2))
    finally:
        store.close()
