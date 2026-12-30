"""Launch SGLang 1.0.1 for a Pdyn or host staging trial.

MC_TENT_CONF may contain {rank} for per-worker routing. Set
STAGING_TRACE_DIR to a fresh directory for optional per-batch measurements.
"""

import json
import os
import sys
import time
from functools import wraps
from pathlib import Path


def trace_loads(cls, directory, rank):
    # Keep all instrumentation out of the production scheduler and IO paths.
    log = (Path(directory) / f"loads-{rank}.jsonl").open("x", buffering=1)
    enqueue = cls.load
    original = cls.load_layer_wise

    @wraps(enqueue)
    def mark_enqueue(self, rid, transfers):
        entered = time.monotonic_ns()
        queued = enqueue(self, rid, transfers)
        if queued:
            # Keep the timestamp with the transfer through cancellation,
            # reordering and the scheduler's pending-to-batch swap.
            self.pending_loads[rid][0]._bench_enqueue_ns = entered
        return queued

    @wraps(original)
    def measured(self, counter_index, request_transfers, ready_event=None):
        queued = min(ts[0]._bench_enqueue_ns for ts in request_transfers)
        pages = [sum(len(t.keys) for t in ts) for ts in request_transfers]
        slots = [len(getattr(ts, "slots", {})) for ts in request_transfers]
        start = time.monotonic_ns()
        result = original(self, counter_index, request_transfers, ready_event)
        end = time.monotonic_ns()
        host = getattr(self, "host", None)
        extra = {}
        if hasattr(self, "_latest") and hasattr(self, "_candidate"):
            extra["balanced"] = True
            pending = getattr(request_transfers[0], "balance", None)
            if len(request_transfers) == 1 and pending is not None:
                epoch, action, frozen = pending
                extra["plan"] = [epoch, action.host, action.via]
                if hasattr(frozen, "active"):
                    extra["profile_index"] = frozen.active
                if hasattr(frozen, "rates"):
                    extra["rates"] = frozen.rates
                if self._latest and self._latest[0] == epoch:
                    extra["sample"] = self._latest[:42]
        print(
            json.dumps(
                dict(
                    queued=queued,
                    start=start,
                    end=end,
                    enqueue_to_load_end_ms=(end - queued) / 1e6,
                    load_ms=(end - start) / 1e6,
                    pages=pages,
                    h2d_slots=slots,
                    staging_enabled=host is not None,
                    totals=dict(host.stats) if host is not None else {},
                    **extra,
                )
            ),
            file=log,
        )
        return result

    cls.load = mark_enqueue
    cls.load_layer_wise = measured


def run_rank(server_args, port_args, gpu_id, tp_rank, *args, **kwargs):
    from sglang.srt.managers.scheduler import run_scheduler_process

    os.environ["MC_TENT_CONF"] = os.environ["MC_TENT_CONF"].replace(
        "{rank}", str(tp_rank)
    )
    backend = server_args.unified_cache_external_linker_backend
    if backend == "mooncake":
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
            MooncakeDirectLinker as linker,
        )
        from mooncake.store.kv_relay import register_gqa

        register_gqa(multiload=True)
    elif backend == "dynamic":
        config = server_args.unified_cache_external_linker_config or {}
        if isinstance(config, str):
            config = json.loads(config)
        if config.get("linker") == "BalancedStagingMooncakeLinker":
            from host_staging_balance_linker import (
                BalancedStagingMooncakeLinker as linker,
            )
        else:
            from mooncake.store.sglang_staging import StagingMooncakeLinker as linker
    else:
        raise ValueError("Expected a Mooncake Pdyn or dynamic staging linker")
    directory = os.getenv("STAGING_TRACE_DIR")
    if directory:
        trace_loads(linker, directory, tp_rank)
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
