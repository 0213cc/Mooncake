"""SGLang dynamic linker for KV-capacity-triggered host staging with Pdyn.

Only import in the cache-owning worker. The ordinary "mooncake" backend
never imports this module and installs no scheduler hooks.
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from sgl_kernel.kvcacheio import transfer_kv_direct, transfer_kv_per_layer_direct_pf_lf
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.runtime_context import get_parallel

from .host_staging import GROUP, GROUPS, PAGE, HostStaging, StagingConfig
from .kv_relay import register_gqa

logger = logging.getLogger(__name__)


def _capacity_wait(adder, req, *, pool):
    # In SGLang 1.0.1 this site is reached after the *final* budget decision
    # under the prefix lock. NO_TOKEN alone also includes chunk/state limits.
    wrapper = getattr(adder.tree_cache, "linker", None)
    if wrapper is None or not isinstance(wrapper.cache_linker, StagingMooncakeLinker):
        return
    budget = adder.memory_budget
    if (
        pool != "prefill_budget"
        or type(budget) is not PrefillBudget
        or budget.has_state_slots
        or budget.unschedulable
        or not (
            adder.can_run_list
            or (adder.running_batch is not None and adder.running_batch.reqs)
            or adder.kv_awaiting_transfer
        )
        or adder._prefill_charge(req)[0] + req.prefix_len >= budget.allocator.size
    ):
        return
    hit = wrapper.hit_markers.get(req.rid)
    if hit and hit.tail_hashes:
        linker = wrapper.cache_linker
        transfer = PoolTransfer(name=PoolName.KV, keys=hit.tail_hashes)
        linker._offer(req.cache_request_handle, linker._keys(transfer), wrapper)


def _after_admission(result, adder, req, *args, **kwargs):
    # The result also tells the scheduler whether *another* request fits.
    # The actual membership of the batch is the authoritative admission.
    if adder.can_run_list and adder.can_run_list[-1] is req:
        wrapper = getattr(adder.tree_cache, "linker", None)
        if wrapper is not None and isinstance(
            wrapper.cache_linker, StagingMooncakeLinker
        ):
            wrapper.cache_linker._admit(req.cache_request_handle, wrapper.cache)


def _release_request(wrapper, request):
    if isinstance(wrapper.cache_linker, StagingMooncakeLinker):
        wrapper.cache_linker.host.cancel(request)


@lru_cache(maxsize=1)
def _install():
    from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if version("sglang") != "1.0.1":
        raise RuntimeError("Host staging requires SGLang 1.0.1 admission hooks")
    hooks = (
        (
            PrefillAdder,
            "_defer_staged_for_capacity_if_idle",
            _capacity_wait,
            HookType.BEFORE,
        ),
        (PrefillAdder, "add_one_req", _after_admission, HookType.AFTER),
        (
            UnifiedCacheLinkerWrapper,
            "release_request",
            _release_request,
            HookType.BEFORE,
        ),
    )
    originals = [getattr(cls, name) for cls, name, *_ in hooks]
    for cls, name, callback, kind in hooks:
        HookRegistry.register(f"{cls.__module__}.{cls.__name__}.{name}", callback, kind)
    HookRegistry.apply_hooks()
    for (cls, name, *_), old in zip(hooks, originals):
        if getattr(cls, name) is old:
            raise RuntimeError(f"Could not install SGLang host staging hook on {name}")
    register_gqa(multiload=True)


class _ClaimedLoad(list):
    """Keep ownership with this request through SGLang's pending -> queue swap."""

    def __init__(self, transfers, slots):
        super().__init__(transfers)
        self.slots = slots


class _MultipathH2D:
    """Two reusable 8 MiB buffers on the peer named by this rank's Pdyn policy."""

    @classmethod
    def from_pdyn(cls, device):
        # Use CUDA ordinals in this process, not physical nvidia-smi indices.
        raw = os.getenv("MC_TENT_CONF", "").strip()
        try:
            conf = json.loads(raw if raw.startswith("{") else Path(raw).read_text())
            (route,) = [
                p["gpu_read_relay"] for p in conf["policy"] if p["name"] == "kv-relay"
            ]
            via = route["via"]
            if (
                route["relay_enabled"] is not True
                or type(route["destination"]) is not int
                or route["destination"] != device
                or type(via) is not int
                or via == device
                or not 0 <= via < torch.cuda.device_count()
                or not torch.cuda.can_device_access_peer(via, device)
                or not torch.cuda.can_device_access_peer(device, via)
            ):
                raise ValueError("No usable Pdyn peer for this GPU")
            relay = cls(device, via)
        except (
            OSError,
            KeyError,
            TypeError,
            ValueError,
            torch.cuda.OutOfMemoryError,
        ) as exc:
            logger.warning("Falling back to direct host KV copies: %s", exc)
            return None
        logger.info("Multipath KV H2D to cuda:%d via cuda:%d (16 MiB)", device, via)
        return relay

    def __init__(self, device, via):
        self.rows = torch.arange(2 * PAGE, dtype=torch.int64, device="cpu")
        self.lanes = []
        for _ in range(2):
            ingress = torch.cuda.Stream(device=via)
            egress = torch.cuda.Stream(device=device)
            with torch.cuda.stream(ingress):
                buf = torch.empty(
                    (2 * GROUP, 2 * PAGE, 4, 128), device=via, dtype=torch.bfloat16
                )
            self.lanes.append((ingress, egress, list(buf.unbind())))

    def copy(self, planes, buffers, src, dst):
        # H2D and the source side of the following copy_ use the same stream.
        # A lane cannot overwrite its scratch until its preceding P2P finishes.
        with ExitStack() as drain:
            for ingress, egress, _ in self.lanes:
                drain.callback(egress.synchronize)
                drain.callback(ingress.synchronize)
            size = self.rows.numel()
            for i, offset in enumerate(range(0, dst.numel(), size)):
                lane = i % len(self.lanes)
                ingress, egress, scratch = self.lanes[lane]
                part = slice(offset, offset + size)
                rows = self.rows[: dst[part].numel()]
                # Keep PyTorch's cross-device copy fences off the direct stream.
                with torch.cuda.stream(egress), torch.cuda.stream(ingress):
                    transfer_kv_per_layer_direct_pf_lf(
                        planes, scratch, src[part], rows, 0, PAGE
                    )
                    self._hop(lane, scratch, buffers, rows, dst[part])

    def _hop(self, lane, scratch, buffers, rows, dst):
        transfer_kv_direct(scratch, buffers, rows, dst, PAGE)


class StagingMooncakeLinker(MooncakeDirectLinker):
    supported_load_modes = frozenset({"layer_wise"})
    _relay_type = _MultipathH2D

    def __init__(self, server_args, params, *, components, extra_config=None, **kwargs):
        cfg = dict(extra_config or {})
        multipath = cfg.pop("host_staging_multipath", False)
        if type(multipath) is not bool:
            raise ValueError("host_staging_multipath must be a boolean")
        config = StagingConfig(
            pages=cfg.pop("host_staging_pages", StagingConfig.pages),
            layers=cfg.pop("host_staging_layers", StagingConfig.layers),
            batch_pages=cfg.pop("host_staging_batch_pages", StagingConfig.batch_pages),
            first_layer=cfg.pop("host_staging_first_layer", None),
            batch_order=cfg.pop("host_staging_batch_order", "layer"),
        )
        cfg.setdefault("linker_load_layer_group", GROUP)
        cfg.setdefault("linker_load_threads", 4)
        pool = params.token_to_kv_pool_allocator.get_kvcache()
        if (
            os.getenv("MC_FIXED_REFILL") != "Pdyn"
            or os.getenv("MC_USE_TENT") != "1"
            or os.getenv("MC_STORE_TENT_NATIVE_RANGE_READS") != "1"
            or cfg["linker_load_layer_group"] != GROUP
            or cfg["linker_load_threads"] != 4
            or cfg.get("linker_load_staging_mb", 0)
            or cfg.get("load_mode", "layer_wise") != "layer_wise"
            or components != {ComponentType.FULL}
            or type(pool) is not MHATokenToKVPool
            or params.page_size != PAGE
            or params.pp_size != 1
            or params.attn_cp_size != 1
            or get_parallel().tp_size != 2
            or get_parallel().attn_tp_size != 2
            or get_parallel().attn_dcp_size != 1
        ):
            raise ValueError(
                "Expected native TENT Pdyn with four workers, full TP2/PP1 GQA"
            )
        _install()
        super().__init__(
            server_args, params, components=components, extra_config=cfg, **kwargs
        )
        self.host = None
        try:
            self._relay = self._relay_type.from_pdyn(self.device) if multipath else None
            self._init_staging(config)
        except BaseException:
            # DirectLinker has already started its load and offload threads.
            super().close()
            raise

    def _init_staging(self, config):
        store = self.storage.store
        if self.storage.config.protocol != "rdma" or not hasattr(
            store, "batch_get_into_host_ranges"
        ):
            raise RuntimeError(
                "Host staging requires the RDMA Store host range binding"
            )
        self._stream = torch.cuda.Stream(device=self.device)
        self._h2d = ThreadPoolExecutor(1, thread_name_prefix="mooncake-h2d")
        self._pool = torch.empty(
            (2, config.slots, GROUP, PAGE, 4, 128),
            device="cpu",
            pin_memory=True,
            dtype=torch.bfloat16,
        )
        code = store.register_buffer(self._pool.data_ptr(), self._pool.nbytes)
        if code not in (0, None):
            raise RuntimeError(f"Mooncake host slot registration failed with {code}")
        try:
            self.host = HostStaging(
                store,
                self._pool.data_ptr(),
                config,
                lambda: bool(self.pending_loads or self.load_queue.unfinished_tasks),
            )
        except BaseException:
            store.unregister_buffer(self._pool.data_ptr())
            raise
        logger.info(
            "Mooncake host staging registered %d MiB per rank for layers [%d, %d)",
            self._pool.nbytes >> 20,
            self.host.group_ids.start * GROUP,
            self.host.group_ids.stop * GROUP,
        )

    def _keys(self, transfer):
        keys, width = self.storage._get_hybrid_page_component_keys(
            list(transfer.keys), transfer
        )
        if transfer.name != PoolName.KV or width != 1:
            raise ValueError("Expected one full KV object per page")
        return self.storage._tag_keys(keys)

    def _offer(self, request, keys, wrapper):
        self.host.offer(request, keys)

    def _admit(self, request, cache):
        ready = self.host.take(request)
        if ready is None:
            return
        claimed = {}
        try:
            transfers = self.pending_loads.get(request.rid)
            if not transfers:
                return  # Now a local hit, a failed allocation, or recomputation.
            # Re-match the physical keys *after* L1-prefix changes. Only logical
            # positions cross TP. Even an empty local result votes on every bit.
            pieces = [
                (key, g)
                for t in transfers
                for key in self._keys(t)
                for g in self.host.group_ids
            ]
            mask = torch.tensor(
                [p in ready for p in pieces], dtype=torch.int32, device="cpu"
            )
            cache._all_reduce_attn_groups(mask, torch.distributed.ReduceOp.MIN)
            selected = {p: ready[p] for p, use in zip(pieces, mask.tolist()) if use}
            if selected:
                self.pending_loads[request.rid] = _ClaimedLoad(transfers, selected)
                claimed = selected
            self.host.stats["claimed"] += len(claimed)
            logger.debug(
                "Mooncake host staging ready=%d claimed=%d", len(ready), len(claimed)
            )
        finally:
            self.host.release(slot for p, slot in ready.items() if p not in claimed)

    def _release(self, transfers):
        if isinstance(transfers, _ClaimedLoad):
            self.host.release(transfers.slots.values())
            transfers.slots.clear()

    def cancel_queued_load(self, rid):
        self._release(self.pending_loads.get(rid))
        return super().cancel_queued_load(rid)

    def reset(self):
        if self.host is not None:
            self.host.reset()
            for transfers in self.pending_loads.values():
                self._release(transfers)
        super().reset()

    def close(self):
        if self.host is None:
            return
        self.reset()
        self.host.close()
        self._h2d.shutdown()
        self._relay = None
        code = self.storage.store.unregister_buffer(self._pool.data_ptr())
        if code not in (0, None):
            logger.error("Mooncake host slot deregistration failed with %s", code)
        else:
            self._pool = None
        logger.info(
            "Mooncake host staging stats (4 MiB slots) %s", dict(self.host.stats)
        )
        self.host = None
        super().close()

    def _relay_pages(self, pages):
        """Split only claimed pages. Keep an odd page on the direct path."""
        return pages // 2

    def _direct_copy(self, planes, buffers, src, dst):
        transfer_kv_per_layer_direct_pf_lf(planes, buffers, src, dst, 0, PAGE)

    def _copy_group(self, start, copies):
        pool = self.pools[PoolName.KV].device_pool
        buffers = [
            *pool.k_buffer[start : start + GROUP],
            *pool.v_buffer[start : start + GROUP],
        ]
        relayed = (
            self._relay_pages(len(copies)) if self._relay and len(copies) > 2 else 0
        )
        if type(relayed) is not int or not 0 <= relayed < len(copies):
            raise ValueError(
                "Expected an integer split with at least one direct host page"
            )
        if relayed:
            # SGLang coalesces consecutive destinations in each peer copy.
            # Carry the host slot along when ordering fragmented GPU pages.
            copies = sorted(copies, key=lambda pair: pair[1])
        # HiCache's page-first direct primitive takes CPU token indices, even
        # though the actual transfer is one complete page per layer.
        slots, rows = np.asarray(copies, dtype=np.int64).T
        offsets = np.arange(PAGE, dtype=np.int64)
        src = torch.from_numpy((slots[:, None] * PAGE + offsets).ravel())
        dst = torch.from_numpy((rows[:, None] + offsets).ravel())
        planes = [self._pool[0], self._pool[1]]
        with torch.cuda.device(self.device), torch.cuda.stream(self._stream):
            try:
                if relayed:
                    split = (len(copies) - relayed) * PAGE
                    self._direct_copy(planes, buffers, src[:split], dst[:split])
                    self._relay.copy(planes, buffers, src[split:], dst[split:])
                else:
                    self._direct_copy(planes, buffers, src, dst)
            finally:
                # Only this worker writes to this stream. Its future covers
                # DMA completion, including partial submits on an exception.
                self._stream.synchronize()
        self.host.stats["copied"] += len(copies)
        if relayed:
            self.host.stats["h2d_relayed"] += relayed

    def _plan(self, requests):
        pages = []
        pool = self.pools[PoolName.KV]
        for transfers in requests:
            slots = getattr(transfers, "slots", {})
            for transfer in transfers:
                keys = self._keys(transfer)
                rows = pool.prepare_locations(transfer.host_indices)
                if len(keys) != len(rows):
                    raise ValueError("Mismatched KV keys and destination pages")
                pages.extend((key, row, slots) for key, row in zip(keys, rows))
        if len({row for _, row, _ in pages}) != len(pages):
            raise ValueError("Overlapping GPU KV destinations")

        sessions = {}
        plan = []
        for group in range(GROUPS):
            layers = range(group * GROUP, (group + 1) * GROUP)
            copies, reads = [], []
            # Two co-batched requests can share a prefix. Pdyn validates
            # disjoint remote objects within a read, so split repeated keys.
            remote = {}
            for key, row, slots in pages:
                slot = slots.get((key, group))
                if slot is not None:
                    copies.append((slot, row))
                else:
                    sessions[key] = None
                    if key in remote:
                        reads.extend(self._remote_reads(remote, layers))
                        remote = {}
                    remote[key] = row
            if remote:
                reads.extend(self._remote_reads(remote, layers))
            plan.append((layers, copies, reads))
        return list(sessions), plan

    def _remote_reads(self, remote, layers):
        return self._range_get_reads(
            PoolName.KV,
            list(remote),
            np.fromiter(remote.values(), dtype=np.int64),
            layers,
        )

    def _mixed_read(self, *read):
        return self._range_get(*read)

    def load_layer_wise(self, counter_index, request_transfers, ready_event=None):
        if not any(isinstance(t, _ClaimedLoad) for t in request_transfers):
            return super().load_layer_wise(
                counter_index, request_transfers, ready_event
            )
        sessions, futures = [], []
        try:
            if ready_event is not None:
                ready_event.synchronize_indices()
            keys, plan = self._plan(request_transfers)
            groups = [layers for layers, _, _ in plan]
            if ready_event is not None:
                ready_event.synchronize()
            # Until this fence the previous forward can still use these rows.
            if keys:
                sessions = keys
                result = self.storage.store.batch_get_session_start(keys)
                if list(result) != [0] * len(keys):
                    raise RuntimeError("Mooncake mixed KV load session start failed")
            completed = 0
            for layers, copies, reads in plan:
                group_futures = []
                futures.append(group_futures)
                if copies:
                    group_futures.append(
                        self._h2d.submit(self._copy_group, layers.start, copies)
                    )
                for read in reads:
                    group_futures.append(
                        self.load_io_executor.submit(self._mixed_read, *read)
                    )
                completed = self._complete_groups(
                    counter_index, groups, futures, completed, block=False
                )
            self._complete_groups(counter_index, groups, futures, completed, block=True)
        except BaseException:
            # The inherited load thread publishes failure on re-raise. Both
            # kinds of writer must have stopped before the rows can be reused.
            wait([f for group in futures for f in group])
            raise
        finally:
            for transfers in request_transfers:
                self._release(transfers)
            if sessions:
                self.storage.store.batch_get_session_end(sessions)
