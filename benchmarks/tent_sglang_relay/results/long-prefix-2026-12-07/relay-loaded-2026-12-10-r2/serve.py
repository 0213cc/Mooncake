import json
import ctypes
import os
import sys
import time
from collections import Counter
from pathlib import Path


def run_rank(server_args, port_args, gpu_id, tp_rank, *args, **kwargs):
    from mooncake import _store
    from sglang.srt.managers.scheduler import run_scheduler_process

    glog = ctypes.CDLL("libglog.so.2")
    set_level = glog._ZN6google12SetVLOGLevelEPKci
    set_level.argtypes = [ctypes.c_char_p, ctypes.c_int]
    set_level(b"proxy_manager", int(os.environ.get("RELAY_ROUTE_LOG", "0")))
    binding = Path(_store.__file__).resolve()
    if binding.parent != Path(os.environ["RELAY_BINDING_DIR"]).resolve():
        raise RuntimeError(f"Unexpected Mooncake binding {binding}")
    directory = Path(os.environ["RELAY_RUN"])
    name = os.environ["RELAY_INSTANCE"]
    expected_visible = "0,1" if name == "A" else "2,3,0,1"
    if os.environ["CUDA_VISIBLE_DEVICES"] != expected_visible or gpu_id != tp_rank:
        raise RuntimeError(f"Unexpected {name} TP/CUDA mapping for rank {tp_rank}")
    os.environ["MC_TENT_CONF"] = str(directory / f"{name}-{tp_rank}.json")
    log = (directory / f"reads-{name}-{tp_rank}.jsonl").open("x", buffering=1)
    print(
        json.dumps(
            {
                "binding": str(binding),
                "visible": os.environ["CUDA_VISIBLE_DEVICES"],
                "gpu_id": gpu_id,
                "tp_rank": tp_rank,
                "native_range_reads": os.environ["MC_STORE_TENT_NATIVE_RANGE_READS"],
                "store_nics": os.environ["MOONCAKE_DEVICE"],
            }
        ),
        file=log,
    )
    counts = Counter()
    layer_ms = []
    manifest = os.environ.get("RELAY_KV_PLACEMENT") if name == "B" else None
    placement = None
    timeline = (
        (directory / f"layers-{tp_rank}.jsonl").open("x", buffering=1)
        if manifest
        else None
    )
    native = _store.MooncakeDistributedStore
    read = native.batch_get_into_multi_buffer_ranges
    end = native.batch_get_session_end

    def read_ranges(store, keys, *ranges, **options):
        nonlocal placement
        if timeline and placement is None and Path(manifest).is_file():
            placement = {
                key: endpoint.rsplit(":", 1)[0] == os.environ["STORAGE_IP"]
                for key, (endpoint, _) in json.loads(Path(manifest).read_text()).items()
            }
        start_ns = time.time_ns() if timeline else None
        start = time.monotonic_ns()
        results = read(store, keys, *ranges, **options)
        layer_ms.append((time.monotonic_ns() - start) / 1e6)
        if timeline and placement is not None:
            end_ns = time.time_ns()
            remote = sum(
                size
                for key, size in zip(keys, results, strict=True)
                if size > 0 and placement.get(key)
            )
            missing = Counter()
            for key, size in zip(keys, results, strict=True):
                if size > 0 and key not in placement:
                    missing[key] += size
            record = [start_ns, end_ns, remote, sum(missing.values())]
            if missing:
                record.append(missing)
            print(json.dumps(record), file=timeline)
        for key, size in zip(keys, results, strict=True):
            if size > 0:
                counts[key] += size
        return results

    def end_session(store, keys, *args, **kwargs):
        result = end(store, keys, *args, **kwargs)
        print(
            json.dumps(
                {
                    "ns": time.time_ns(),
                    "layer_ms": layer_ms.copy(),
                    "bytes": {key: counts.pop(key, 0) for key in dict.fromkeys(keys)},
                }
            ),
            file=log,
        )
        layer_ms.clear()
        return result

    native.batch_get_into_multi_buffer_ranges = read_ranges
    native.batch_get_session_end = end_session
    return run_scheduler_process(
        server_args, port_args, gpu_id, tp_rank, *args, **kwargs
    )


if __name__ == "__main__":
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        launch_server(
            prepare_server_args(sys.argv[1:]), run_scheduler_process_func=run_rank
        )
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
