"""TP2 fixed-address calibration for the opt-in SGLang host balance linker.

Run on an isolated Store with >=12 GiB free remotely. The two local workers
need 12 GiB of pinned DRAM each and room for the target, reference and
scratch buffers. Only the new, random measurement keys are removed.
"""

import argparse
import csv
import ctypes
import json
import multiprocessing
import os
import random
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter_ns as now
from types import SimpleNamespace

from host_staging_balance import Controller, Sample
from host_staging_online import calibration_grid


N = 128
MIB = 1 << 20


def schedule(quick, rounds, seed):
    actions = [(0, 0), (N, 64), (64, 32)]
    if not quick:
        actions = [(0, 0), (N, 0), (N, 64), (N, 56), (N, 72)]
        for k in (24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 76, 80, 88, 96):
            actions.extend(
                (k, v) for v in sorted({2 * ((k * j + 16) // 32) for j in range(6, 12)})
            )
    yield from rotation(actions, rounds, seed)


def rotation(actions, rounds, seed):
    n = len(actions)
    for i in range(-1, rounds):
        order = list(actions)
        if i >= 0:
            random.Random(seed + i // n).shuffle(order)
            offsets = [0] + [(j + 1) // 2 if j % 2 else -j // 2 for j in range(1, n)]
            order = [order[(i + offset) % n] for offset in offsets]
        for pos, action in enumerate(order):
            yield i, pos, *action


def trials(args):
    if not args.lengths:
        for i, pos, k, v in schedule(args.quick, args.rounds, args.seed):
            yield i, pos, N, k, v
        return
    actions = [
        (a.pages, a.host, a.via) for n in args.lengths for a in calibration_grid(n)
    ]
    yield from rotation(actions, args.rounds, args.seed)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def remove_private_key(store, key):
    # Only the worker that wrote this unique key can reach this callback.
    # The executors have drained but our final read lease may still be live.
    status = store.remove(key, True)
    if status != 0 and store.is_exist(key) != 0:
        raise RuntimeError(f"Calibration object cleanup failed ({status})")


def bind(node):
    """Only in a dedicated subprocess, before pinned allocations."""
    lib = ctypes.CDLL("libnuma.so.1", use_errno=True)
    mask = ctypes.c_ulong(1 << node)
    if lib.set_mempolicy(2, ctypes.byref(mask), 64) != 0:
        raise OSError(ctypes.get_errno(), "set_mempolicy(MPOL_BIND)")


def check_numa(tensor, node):
    """Check actual residency after RDMA, including any recycled pinned pages."""
    import numpy as np

    query = ctypes.CDLL("libnuma.so.1", use_errno=True).move_pages
    query.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    page = os.sysconf("SC_PAGE_SIZE")
    first = tensor.data_ptr() // page * page
    end = tensor.data_ptr() + tensor.nbytes
    for start in range(first, end, 65536 * page):
        addresses = np.arange(
            start, min(start + 65536 * page, end), page, dtype=np.uintp
        )
        status = np.full(len(addresses), -1, dtype=np.int32)
        if (
            query(0, len(addresses), addresses.ctypes.data, None, status.ctypes.data, 0)
            < 0
        ):
            raise OSError(ctypes.get_errno(), "move_pages query failed")
        require(
            bool((status == node).all()), f"Pinned pool is not entirely on NUMA {node}"
        )


def setup_link(rank, store, stack, host, dst):
    import torch
    from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
        _mha_device_pool_entry,
    )
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        LayerWiseLoadCounter,
    )
    from mooncake.store.sglang_staging import PoolName, StagingMooncakeLinker
    from host_staging_balance_linker import _MeasuredRelay

    class Probe(StagingMooncakeLinker):
        # Exercise the ordinary SGLang load implementation with the same
        # CUDA event boundaries as the live feedback path. No controller.
        def _relay_pages(self, pages):
            return self.via

        def _range_get(self, name, keys, *args):
            begin = now()
            result = super()._range_get(name, keys, *args)
            self.p.append((begin, now(), len(keys)))
            return result

        def _direct_copy(self, *args):
            self._relay.start.record(self._stream)
            super()._direct_copy(*args)
            self._relay.direct.record(self._stream)

        def _copy_group(self, start, copies):
            relay = self._relay
            relay.used = 0
            begin = now()
            super()._copy_group(start, copies)
            self.h.append((begin, now(), len(copies)))
            d = relay.start.elapsed_time(relay.direct)
            self.times.append((d, relay.times()[1] if relay.used else 0))

    link = Probe.__new__(Probe)
    link.device = torch.device("cuda", rank)
    link._relay = _MeasuredRelay.from_pdyn(rank)
    require(link._relay is not None, "No Pdyn peer")
    link._relay.measure = True
    link._pool = host
    link._stream = torch.cuda.Stream(device=link.device)
    link.storage = SimpleNamespace(
        store=store,
        _tag_keys=lambda keys: keys,
        _get_hybrid_page_component_keys=lambda keys, transfer: (keys, 1),
    )
    pool = SimpleNamespace(
        k_buffer=list(dst[:48].unbind()),
        v_buffer=list(dst[48:].unbind()),
        k_scale_buffer=None,
        native_k_scale_buffer=None,
    )
    link.pools = {
        PoolName.KV: _mha_device_pool_entry(
            PoolName.KV, pool, {i: i for i in range(48)}, 512
        )
    }
    link.staging = None
    link.num_layers, link.load_layer_group, link.load_threads = 48, 4, 4
    link.host = SimpleNamespace(
        stats=Counter(), release=lambda slots: link.released.extend(slots)
    )
    link._h2d = stack.enter_context(ThreadPoolExecutor(1))
    link.load_io_executor = stack.enter_context(ThreadPoolExecutor(link.load_threads))
    link.layer_done_counter = LayerWiseLoadCounter(link.num_layers)
    return link


def measure(args, rank, barrier, stream, stack):
    import torch
    from mooncake import _store
    from mooncake.store.host_staging import (
        GROUPS,
        OBJECT_BYTES,
        PAGE,
        PLANE_BYTES,
        SLOT_BYTES,
    )
    from mooncake.store.sglang_staging import PoolName, _ClaimedLoad

    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    store = _store.MooncakeDistributedStore()
    require(
        store.setup(
            os.environ["INFERENCE_IP"],
            "P2PHANDSHAKE",
            0,
            16 * MIB,
            "rdma",
            os.environ["MOONCAKE_DEVICE"],
            os.environ["MOONCAKE_MASTER"],
        )
        == 0,
        "Mooncake setup failed",
    )
    stack.callback(store.close)
    keys = [f"balance-{uuid.uuid4().hex}" for _ in range(N)]
    shape = PAGE, 4, 128
    if args.node is not None:
        bind(args.node)
    src = torch.empty(N, 2, 48, *shape, pin_memory=True, dtype=torch.bfloat16)
    host = torch.empty(2, GROUPS * N, 4, *shape, pin_memory=True, dtype=torch.bfloat16)
    device = torch.device("cuda", rank)
    buf = torch.empty(src.numel() + 2 * MIB, dtype=torch.bfloat16, device=device)
    dst = buf[MIB:-MIB].view(96, N * PAGE, 4, 128)
    torch.manual_seed(20261228 + rank)
    raw = torch.randint(-32768, 32768, src.shape, dtype=torch.int16, device=device)
    src.view(torch.int16).copy_(raw)
    ref = raw.permute(1, 2, 0, 3, 4, 5).contiguous().view_as(dst)
    del raw

    def unregister(tensor):
        # Hold all tensors until the thread pools and transfers have drained.
        store.unregister_buffer(tensor.data_ptr())

    for t in (src, dst, host):
        require(
            store.register_buffer(t.data_ptr(), t.nbytes) == 0, "Register buffer failed"
        )
        stack.callback(unregister, t)
    for key, data in zip(keys, src):
        require(
            store.put_from(key, data.data_ptr(), OBJECT_BYTES) == 0, "Remote put failed"
        )
        stack.callback(remove_private_key, store, key)
    barrier.wait(timeout=240)
    plane = N * GROUPS
    for g in range(GROUPS):
        for j in range(0, N, 16):
            offsets = [
                [s * PLANE_BYTES, (plane + s) * PLANE_BYTES]
                for s in range(g * N + j, g * N + j + 16)
            ]
            sizes = store.batch_get_into_host_ranges(
                keys[j : j + 16],
                host.data_ptr(),
                offsets,
                [g * PLANE_BYTES, (g + GROUPS) * PLANE_BYTES],
                [PLANE_BYTES] * 2,
                OBJECT_BYTES,
            )
            require(list(sizes) == [SLOT_BYTES] * 16, "RDMA read failed")
    expected = src.view(N, 2, GROUPS, 4, *shape).permute(1, 2, 0, 3, 4, 5, 6)
    require(
        torch.equal(
            host.view_as(expected).view(torch.int16), expected.view(torch.int16)
        ),
        "Host data mismatch",
    )
    if args.node is not None:
        check_numa(host, args.node)

    link = setup_link(rank, store, stack, host, dst)
    for i, pos, n, k, v in trials(args):
        tr = SimpleNamespace(
            name=PoolName.KV, keys=keys[:n], host_indices=torch.arange(PAGE * n)
        )
        slots = {(keys[j], g): g * N + j for j in range(k) for g in range(GROUPS)}
        batch = [_ClaimedLoad([tr], slots.copy()) if slots else [tr]]
        link.h, link.p, link.times, link.released = [], [], [], []
        link.via = v
        link.host.stats.clear()
        buf.view(torch.int16).fill_(i % 317 + 1)
        torch.cuda.synchronize(device)
        counter = link.layer_done_counter
        index = counter.update_producer()
        barrier.wait(timeout=240)
        begin = now()
        link.load_layer_wise(index, batch)
        end = now()
        require(counter.finish(index), "Unpublished layers")
        barrier.wait(timeout=240)
        require(
            torch.equal(dst[:, : n * PAGE].view(torch.int16), ref[:, : n * PAGE]),
            "GPU bit mismatch",
        )
        if n < N:
            require(
                bool((dst[:, n * PAGE :].view(torch.int16) == i % 317 + 1).all()),
                "Inactive KV page overwritten",
            )
        for pad in (buf[:MIB], buf[-MIB:]):
            require(bool((pad.view(torch.int16) == i % 317 + 1).all()), "GPU overrun")
        require(sorted(link.released) == sorted(slots.values()), "Slot mismatch")
        require(link.host.stats["h2d_relayed"] == GROUPS * v, "Peer page count")
        for records, pages in ((link.h, k), (link.p, n - k)):
            require(sum(z[2] for z in records) == GROUPS * pages, "Path page count")
        record = dict(
            order=[i, pos, n, k, v],
            begin=begin,
            end=end,
            times=link.times,
            first=min(z[0] for z in link.h + link.p),
            h=max((z[1] for z in link.h), default=0),
            p=max((z[1] for z in link.p), default=0),
        )
        print(json.dumps(record), file=stream, flush=True)
        barrier.wait(timeout=240)


def worker(args, rank, barrier):
    try:
        # Set before loading Mooncake or initializing CUDA.
        os.environ["MC_TENT_CONF"] = os.environ["MC_TENT_CONF"].replace(
            "{rank}", str(rank)
        )
        if args.cpus:
            a, b = map(int, args.cpus[rank].split("-"))
            os.sched_setaffinity(0, range(a, b + 1))
        with (args.output / f"rank-{rank}.jsonl").open(
            "x"
        ) as stream, ExitStack() as stack:
            measure(args, rank, barrier, stream, stack)
    except BaseException:
        barrier.abort()
        raise


def combine(pair):
    a, b = pair
    require(a["order"] == b["order"], "TP ranks executed different actions")
    if len(a["order"]) == 4:  # Original single-size traces.
        i, pos, k, v = a["order"]
        n = N
    else:
        i, pos, n, k, v = a["order"]
    start = min(t["first"] for t in pair)
    end = max(t["end"] for t in pair)
    begin = min(t["begin"] for t in pair)
    h, p = [max(t[path] for t in pair) for path in ("h", "p")]
    groups = [z for t in pair for z in t["times"]]
    require(len(groups) == (24 if k else 0), "Missing H2D group times")
    d, r = [median(z[j] for z in groups) if groups else 0 for j in (0, 1)]
    row = dict(
        bg="i",
        round=i,
        pos=pos,
        pages=n,
        host=k,
        via=v,
        pre=(start - begin) / 1e6,
        post=(end - max(h, p)) / 1e6,
        span=(end - begin) / 1e6,
        H=(h - start) / 1e6 if h else 0,
        P=(p - start) / 1e6 if p else 0,
        hd=d,
        hr=r,
    )
    sample = Sample.from_row(row)
    require(abs(sample.finish - row["span"]) < 1e-6, "Mismatched endpoints")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="New directory for timings and fit.csv"
    )
    parser.add_argument("--node", type=int, choices=range(64), metavar="NUMA")
    parser.add_argument(
        "--cpus",
        nargs=2,
        metavar=("RANK0", "RANK1"),
        help="CPU ranges, e.g. 50-69 72-91",
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=76344)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Only two pure paths and 64/32 for smoke tests",
    )
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        help="Measure online controller anchors in pages (1..128) instead of the legacy sweep",
    )
    args = parser.parse_args()
    if args.lengths and (
        args.quick
        or len(set(args.lengths)) != len(args.lengths)
        or not all(1 <= n <= N for n in args.lengths)
    ):
        parser.error("Use unique --lengths in 1..128 without --quick")
    if (
        args.rounds < 2
        or os.getenv("MC_FIXED_REFILL") != "Pdyn"
        or "{rank}" not in os.getenv("MC_TENT_CONF", "")
    ):
        parser.error(
            "Require >=2 rounds, MC_FIXED_REFILL=Pdyn and MC_TENT_CONF containing {rank}"
        )
    args.output.mkdir()
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    workers = [ctx.Process(target=worker, args=(args, r, barrier)) for r in range(2)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    require(all(w.exitcode == 0 for w in workers), "Calibration failed")
    traces = [
        list(
            map(json.loads, (args.output / f"rank-{r}.jsonl").read_text().splitlines())
        )
        for r in range(2)
    ]
    order = list(trials(args))
    for trace in traces:
        require([tuple(x["order"]) for x in trace] == order, "Incomplete trial")
    rows = [combine(pair) for pair in zip(*traces) if pair[0]["order"][0] >= 0]
    model = Controller(Sample.from_row(row) for row in rows)
    with (args.output / "fit.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} paired loads at {sorted(model.tolerance)} pages")
    if not args.lengths:
        print(f"Initial split {model.choose(N, pool=96)}")


if __name__ == "__main__":
    main()
