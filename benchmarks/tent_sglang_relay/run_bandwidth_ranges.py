"""Two-process Store timing driver. Run on the SGLang receiver after the share study."""

import argparse
import ctypes
import hashlib
import itertools
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

from bandwidth_open import PLAN_SHA256, layout
from bandwidth_ranges import (
    COUNTS,
    LAYER_BYTES,
    MARKER,
    NIC,
    PAGE_BYTES,
    PROBES,
    PROFILES,
    RANK_CPUS,
    SIZES,
    VISIBLE,
    analyze,
    load,
    order,
    read_config,
    read_run,
    require,
    sha256,
    workload,
)
from bandwidth_replay import check_transport, plans
from bandwidth_share import verify
from monitor import sample
from prefix_archive import compress, write


def choose_keys(root):
    ids = load(root / "seed/page_index.json")
    actual = load(Path(os.environ["RELAY_KV_PLACEMENT"]))
    require(
        set(ids) == set(actual)
        and sorted(ids.values()) == list(range(sum(SIZES)))
        and all(
            endpoint.rsplit(":", 1)[0] == os.environ["STORAGE_IP"]
            and size == PAGE_BYTES
            for endpoint, size in actual.values()
        ),
        "Wrong remote KV snapshot",
    )
    return sorted(ids, key=ids.get)


def session(keys, base, start, count):
    group = keys[start : start + count]
    require(len(group) == count, "Invalid selection")
    sizes = [[LAYER_BYTES] for _ in group]
    addresses = [base + i * PAGE_BYTES for i in range(count)]
    args = [
        (group, [[a + offset] for a in addresses], sizes, [[offset] for _ in group])
        for offset in range(0, PAGE_BYTES, LAYER_BYTES)
    ]
    return (start, count, group, args, [0] * count, [LAYER_BYTES] * count)


def read_session(store, prepared):
    start, count, keys, calls, ok, expected = prepared
    durations = []
    clock = time.monotonic_ns
    begin = time.time_ns()
    if store.batch_get_session_start(keys) != ok:
        raise RuntimeError("Cannot start session")
    try:
        for args in calls:
            tic = clock()
            result = store.batch_get_into_multi_buffer_ranges(*args)
            durations.append(clock() - tic)
            if result != expected:
                raise RuntimeError("Incomplete ranged read")
    finally:
        if store.batch_get_session_end(keys) != 0:
            raise RuntimeError("Cannot close session")
    end = time.time_ns()
    return [start, count, begin, end, durations]


def stage_probe(store, gpu, keys, begin, marker):
    import torch

    group = session(keys, gpu.data_ptr(), begin, max(COUNTS))
    gpu.fill_(marker)
    torch.cuda.synchronize()
    read_session(store, group)
    reference = []
    for dst, key in zip(gpu, group[2], strict=True):
        page = store.get(key)
        require(
            len(page) == PAGE_BYTES and dst.cpu().numpy().tobytes() == page,
            "GPU bytes differ from whole-object read",
        )
        reference.append(hashlib.sha256(page).hexdigest())
    return reference


def affinity(cpus, pin=False):
    # RDMA workers can widen affinity during setup. Reapply the rank's
    # assigned set after all connections and the staging pool are warm.
    count = 0
    for path in Path("/proc/self/task").iterdir():
        try:
            tid = int(path.name)
            if pin:
                os.sched_setaffinity(tid, cpus)
            require(
                os.sched_getaffinity(tid) <= cpus, "Worker left its assigned CPU set"
            )
            count += 1
        except ProcessLookupError:
            pass
    require(count > 0, "Missing reader threads")
    return count


def exercise(store, gpu, root, block, barrier, conn, verbosity, cpus):
    keys = choose_keys(root)
    # Enable per-read logging only during the routing probe.
    for name in (b"proxy_manager", b"nvlink_transport"):
        verbosity(name, 1)
    try:
        read_session(store, session(keys, gpu.data_ptr(), 0, 48))
    finally:
        for name in (b"proxy_manager", b"nvlink_transport"):
            verbosity(name, 0)

    reference = [stage_probe(store, gpu, keys, PROBES[0], 0xA5)]
    warm, measure = workload(block)
    # Allocate Python argument lists outside all timed intervals.
    jobs = [session(keys, gpu.data_ptr(), start, n) for start, n in measure]
    for start, n in warm:
        prepared = session(keys, gpu.data_ptr(), start, n)
        barrier.wait(timeout=120)
        read_session(store, prepared)
    counts = [affinity(cpus, pin=True)]
    conn.send("ready")
    require(conn.recv() == "start", "Missing measurement gate")
    rows = []
    for job in jobs:
        barrier.wait(timeout=120)
        rows.append(read_session(store, job))
    counts.append(affinity(cpus))
    conn.send("finished")
    require(conn.recv() == "check", "Missing post-run gate")
    reference.append(stage_probe(store, gpu, keys, PROBES[1], 0x5A))
    return reference, rows, counts


def worker(rank, root, work, output, block, barrier, conn):
    log = work / f"reader-{rank}.log"
    with log.open("xb") as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
    first, last = RANK_CPUS[rank]
    cpus = set(range(first, last + 1))
    os.sched_setaffinity(0, cpus)
    os.environ["MC_TENT_CONF"] = str(work / f"B-{rank}.json")
    import torch
    from mooncake import _store

    verbosity = ctypes.CDLL("libglog.so.2")._ZN6google12SetVLOGLevelEPKci
    verbosity.argtypes = [ctypes.c_char_p, ctypes.c_int]
    info = dict(
        rank=rank,
        binding=sha256(Path(_store.__file__)),
        visible=os.environ["CUDA_VISIBLE_DEVICES"],
        cpus=[first, last],
    )
    require(
        info["binding"] == os.environ["RANGE_SHA256"]
        and info["visible"] == VISIBLE
        and os.environ["MOONCAKE_DEVICE"] == ",".join(NIC)
        and os.environ["MC_STORE_TENT_NATIVE_RANGE_READS"] == "1"
        and os.environ["MC_USE_TENT"] == "1",
        "Unexpected runtime",
    )
    torch.cuda.set_device(rank)
    store = _store.MooncakeDistributedStore()
    require(
        store.setup(
            os.environ["INFERENCE_IP"],
            "P2PHANDSHAKE",
            0,
            64 << 20,
            "rdma",
            os.environ["MOONCAKE_DEVICE"],
            os.environ["MOONCAKE_MASTER"],
        )
        == 0,
        "Cannot connect to Store",
    )
    try:
        gpu = torch.full(
            (max(COUNTS), PAGE_BYTES), 0x3C, dtype=torch.uint8, device=f"cuda:{rank}"
        )
        torch.cuda.synchronize()
        require(
            store.register_buffer(gpu.data_ptr(), gpu.numel()) == 0,
            "GPU registration failed",
        )
        try:
            info["references"], rows, info["thread_counts"] = exercise(
                store, gpu, root, block, barrier, conn, verbosity, cpus
            )
        finally:
            require(store.unregister_buffer(gpu.data_ptr()) == 0, "GPU release failed")
    finally:
        store.close()
    compress(output / f"rank-{rank}.jsonl.gz", rows)
    write(work / f"probe-{rank}.json", info)


def counters(root, ranks):
    groups = {int((root / p).read_text()) for p in ("seed/A.pid", "holder/segment.pid")}
    opts = SimpleNamespace(ports=[int(os.environ["PORT_A"])], nics=NIC)
    data = sample(opts)
    apps = data.pop("apps")
    data["gpus"] = len({gpu for gpu, _, _ in apps})
    data["groups_ok"] = all(pid in ranks or group in groups for _, pid, group in apps)
    require(
        data["groups_ok"] and ranks <= {pid for _, pid, _ in apps},
        "Unexpected GPU processes",
    )
    data["donor"] = data.pop("servers")["A"]
    return data


def measure(root, work, dest, block):
    context = mp.get_context("spawn")
    barrier = context.Barrier(2)
    pipes = []
    workers = []
    samples = []
    try:
        for rank in (0, 1):
            parent, child = context.Pipe()
            job = context.Process(
                target=worker, args=(rank, root, work, dest, block, barrier, child)
            )
            job.start()
            child.close()
            workers.append(job)
            pipes.append(parent)
        pids = {job.pid for job in workers}
        for pipe in pipes:
            require(pipe.poll(240) and pipe.recv() == "ready", "Preflight failed")
        samples.append(counters(root, pids))
        for pipe in pipes:
            pipe.send("start")
        limit = time.monotonic() + 180
        while not all(pipe.poll() for pipe in pipes):
            stop = time.monotonic() + 1
            samples.append(counters(root, pids))
            require(time.monotonic() < limit, "Stalled range test")
            time.sleep(max(0, stop - time.monotonic()))
        for pipe in pipes:
            require(pipe.recv() == "finished", "Ranged read failed")
        samples.append(counters(root, pids))
        for pipe in pipes:
            pipe.send("check")
        for job in workers:
            job.join(timeout=180)
            require(job.exitcode == 0, "Postflight failed")
        compress(dest / "monitor.jsonl.gz", samples)
    finally:
        for pipe in pipes:
            pipe.close()
        for job in workers:
            if job.is_alive():
                job.terminate()
                job.join(10)
            if job.is_alive():
                job.kill()
                job.join()


def configure(root, arm, rank, work, dest, profile):
    name = "d01" if arm == "direct" else "r01"
    config = load(root / name / f"B-{rank}.json")
    rdma = config["transports"]["rdma"]
    if arm != "direct":
        rdma["relay_rail_path"] = str(work / "rails")
    config["transports"]["nvlink"]["relay_rdma_ready"] = arm == "ready"
    read_config(config, rank, arm, profile, str(work / "rails"))
    write(work / f"B-{rank}.json", config)
    config.pop("rpc_server_hostname")
    if arm != "direct":
        rdma["relay_rail_path"] = "RUN/rails"
    write(dest / f"config-{rank}.json", config)


def finish(work, dest, rank, arm):
    log = (work / f"reader-{rank}.log").read_text(errors="replace").splitlines()
    check_transport(log)
    route = plans(log, rank, arm != "direct")
    info = load(work / f"probe-{rank}.json")
    info.update(route=route, ready_copies=sum(MARKER in line for line in log))
    write(dest / f"probe-{rank}.json", info)


def check_layout(root):
    env = os.environ
    layout(root, env["INFERENCE_IP"], env["STORAGE_IP"], env["MODEL_PATH"])
    checks = counters(root, set())
    require(
        not checks["donor"]["num_running_reqs"]
        and not checks["donor"]["num_queue_reqs"],
        "Donor busy",
    )


def provenance(root, prior):
    schedule = verify(prior)
    names = list(itertools.chain.from_iterable(b.values() for b in schedule))
    (binding,) = (Path(os.environ["RANGE_OVERLAY"]) / "mooncake").glob("_store.*.so")
    require(
        len(names) == 12
        and set(load(prior / "summary.json")["arms"]) == set(names)
        and load(prior / "source.json")["binding_sha256"]
        == os.environ["RELAY_EXPECTED_SHA256"]
        and sha256(binding) == os.environ["RANGE_SHA256"]
        and sha256(root / "plan.json") == PLAN_SHA256
        and sha256(prior / "relay.json") == PROFILES["relay"],
        "Missing share-stage results or unexpected build",
    )
    return dict(
        binding=sha256(binding),
        donor_binding=os.environ["RELAY_EXPECTED_SHA256"],
        previous_end_ns=load(prior / names[-1] / "window.json")["end_ns"],
        previous_summary_sha256=sha256(prior / "summary.json"),
        pages=sum(SIZES),
        layer_size=LAYER_BYTES,
    )


def run(root, dest, scratch, prior):
    source = provenance(root, prior)
    if not dest.exists():
        dest.mkdir()
        write(dest / "order.json", order())
        write(dest / "source.json", source)
        shutil.copyfile(prior / "relay.json", dest / "profile.json")
    require(
        load(dest / "source.json") == source
        and [list(b.items()) for b in load(dest / "order.json")]
        == [list(b.items()) for b in order()]
        and sha256(dest / "profile.json") == PROFILES["relay"],
        "Existing series has different inputs",
    )
    profile = load(dest / "profile.json")
    ref = None
    for block, group in enumerate(order(), 1):
        for arm, name in group.items():
            output, work = dest / name, scratch / name
            if not (output / "verified").exists():
                print("Preparing", name, time.strftime("%FT%TZ", time.gmtime()))
                check_layout(root)
                work.mkdir(parents=True)
                output.mkdir()
                for rank in (0, 1):
                    configure(root, arm, rank, work, output, profile)
                measure(root, work, output, block)
                for rank in (0, 1):
                    finish(work, output, rank, arm)
                check_layout(root)
            report, ref = read_run(output, arm, block, source["binding"], profile, ref)
            (output / "verified").touch()
            print(
                "Verified",
                name,
                report["single_ms"],
                report["hardware"]["relay_fraction"],
            )
    results = analyze(dest)
    write(dest / "summary.json", results)
    print("Range replay verified", results["proceed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    run(
        Path(os.environ["RELAY_ROOT"]),
        args.dest.resolve(),
        args.scratch.resolve(),
        args.source,
    )
