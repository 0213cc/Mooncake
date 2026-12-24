"""Optional TENT routes and SGLang adapters for native KV range reads.

Enable native session reads with MC_STORE_TENT_NATIVE_RANGE_READS=1.
For MC_FIXED_REFILL=Pdyn, pass the entire worker range to the Store, up to
72 pages. The two named routes must be configured before starting TENT.
"""

from copy import deepcopy


def build_refill_config(config):
    """Split a shared-port TENT bandwidth policy into two named KV routes.

    Keep ordinary memory traffic on the default route. Both bandwidth
    endpoints select the same path so TENT will not split the pages again.
    """
    result = deepcopy(config)
    try:
        original, default = result["policy"]
        relay = original["gpu_read_relay"]
        profile = relay["adaptive"]["bandwidth"]
        valid = (
            original["name"] == "bandwidth-read"
            and default["name"] == "memory_default"
            and "devices" not in original
            and "devices" not in default
            and relay["relay_enabled"] is True
            and profile["version"] == 2
            and all(isinstance(profile[key], dict) for key in ("isolated", "pipelined"))
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Expected a TENT bandwidth policy and memory default") from exc
    if not valid:
        raise ValueError("Expected a shared-port version 2 GPU read relay policy")
    result["policy"] = [default]
    for name, share in (("kv-relay", 1.0), ("kv-direct", 0.0)):
        rule = deepcopy(original)
        rule["name"] = name
        bandwidth = rule["gpu_read_relay"]["adaptive"]["bandwidth"]
        for state in ("isolated", "pipelined"):
            bandwidth[state].update(share=share, offset_bytes=0)
        result["policy"].append(rule)
    return result


def read_page_batches(store, keys, ptrs, sizes, offsets, *, page_cap=6):
    """Limit synchronous reads within an open Store session to whole pages.

    Use this for bounded direct or fixed-share reads. Pdyn schedules its own
    child batches and needs the unsplit worker range.
    """
    if type(page_cap) is not int or page_cap < 1:
        raise ValueError("Expected a positive integer page cap")
    if not len(keys) == len(ptrs) == len(sizes) == len(offsets):
        raise ValueError("Mismatched KV page arrays")
    result = []
    for start in range(0, len(keys), page_cap):
        part = slice(start, start + page_cap)
        values = store.batch_get_into_multi_buffer_ranges(
            keys[part], ptrs[part], sizes[part], offsets[part]
        )
        if len(values) != len(keys[part]):
            raise RuntimeError("Incomplete native KV read")
        result.extend(values)
    return result


def register_gqa(*, multiload=False):
    """Register the TP2 Qwen GQA direct linker in the current SGLang worker.

    Select multiload for the four-layer reader with the 48-layer KV layout.
    """
    import torch
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
        register_stack_strategy,
    )
    from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
        DevicePoolGroup,
        PoolName,
        _mha_device_pool_entry,
    )
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    if multiload:
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
            _KvStrategy as Base,
        )
    else:
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
            _PlainKvStrategy as Base,
        )

    class QwenGQA(Base):
        def matches(self, kvcache, components):
            return type(kvcache) is MHATokenToKVPool and components == {
                ComponentType.FULL
            }

        def build_direct_linker_pool_group(self, *, kvcache, params, page_size):
            layers = kvcache.layer_num
            if (
                page_size != kvcache.page_size
                or page_size != 512
                or params.mtp_draft_device_pools
                or params.sidecar_draft_device_pools
                or kvcache.use_hnd
                or layers not in ((48,) if multiload else (48, 64))
                or len(kvcache.k_buffer) != layers
                or len(kvcache.v_buffer) != layers
                or any(
                    buf.dtype != torch.bfloat16
                    or tuple(buf.shape[1:]) != (4, 128)
                    or not buf.is_contiguous()
                    for buf in (*kvcache.k_buffer, *kvcache.v_buffer)
                )
            ):
                raise ValueError("Expected full, unquantized TP2 Qwen NHD KV, no draft")
            entry = _mha_device_pool_entry(
                PoolName.KV, kvcache, {i: i for i in range(layers)}, page_size
            )
            return DevicePoolGroup([entry], layers, page_size, rank_replicated=False)

    register_stack_strategy(QwenGQA())
