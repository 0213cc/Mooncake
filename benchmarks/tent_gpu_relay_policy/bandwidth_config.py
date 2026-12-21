"""Emit a standalone TENT config for a reader rank on the four-NIC testbed."""

import argparse
import copy
import json
import math
import sys
from pathlib import Path

DEFAULT_PROFILE = Path(__file__).resolve().parents[2] / "policy/bandwidth-profile.json"
PROXY_WORKERS = 8
CHUNK_BYTES = 4 << 20
DEFAULT_CHUNKS = 64
RAILS = ["mlx5_4", "mlx5_5", "mlx5_6", "mlx5_7"]


def read_profile(path):
    # Holdout plans embed the calibrated parameters so that an archived
    # window never depends on the current contents of a mutable profile.
    values = (
        copy.deepcopy(path)
        if isinstance(path, dict)
        else json.loads(Path(path).read_text(encoding="utf-8"))
    )
    if not isinstance(values, dict) or type(values.get("version")) is not int:
        raise ValueError("Unexpected bandwidth profile version")
    if values["version"] == 2:
        if set(values) != {"version", "isolated", "pipelined", "split_alignment"}:
            raise ValueError("Unexpected allocation fields")
        align = values["split_alignment"]
        if type(align) is not int or not 0 < align < 2**64 or align & (align - 1):
            raise ValueError("Invalid allocation alignment")
        for name in ("isolated", "pipelined"):
            line = values[name]
            if (
                not isinstance(line, dict)
                or set(line) != {"share", "offset_bytes"}
                or type(line["share"]) not in (int, float)
                or not 0 <= line["share"] <= 1
                or type(line["offset_bytes"]) is not int
                or not 0 <= line["offset_bytes"] < 2**64
            ):
                raise ValueError("Invalid allocation line")
        return values
    costs = {
        "direct_us_per_mib",
        "shared_us_per_mib",
        "relay_us_per_mib",
        "startup_us",
        "common_us_per_mib",
        "feedback_weight",
        "max_bias_us",
    }
    flags = {"use_backlog", "use_ingress"}
    sizes = {"version", "feedback_ttl_us", "split_alignment"}
    if set(values) != costs | flags | sizes:
        raise ValueError("Unexpected bandwidth profile fields")
    if (
        any(type(values[k]) is not bool for k in flags)
        or any(type(values[k]) is not int or not 0 <= values[k] < 2**64 for k in sizes)
        or any(
            type(values[k]) not in (float, int)
            or not 0 <= values[k] <= sys.float_info.max / (8 * 2**64)
            for k in costs
        )
    ):
        raise ValueError("Invalid bandwidth profile value")
    align = values["split_alignment"]
    if (
        values["version"] != 1
        or values["direct_us_per_mib"] <= values["shared_us_per_mib"]
        or not values["relay_us_per_mib"]
        or values["feedback_weight"] > 1
        or (
            values["feedback_weight"]
            and not (values["feedback_ttl_us"] and values["max_bias_us"])
        )
        or not align
        or align & (align - 1)
    ):
        raise ValueError("Invalid path costs, feedback or split alignment")
    return values


def configuration(
    host,
    rank,
    *,
    relay_enabled=False,
    profile=DEFAULT_PROFILE,
    fixed_fraction=None,
    rail_path=None,
    no_feedback=False,
    no_backlog=False,
    no_ingress=False,
    max_inflight_bytes=None,
    max_inflight_slots=None,
    relay_depth=1,
    staging_chunks=DEFAULT_CHUNKS,
    relay_metrics=False,
):
    if not host or type(rank) is not int or rank not in (0, 1):
        raise ValueError("Expected a reader hostname and rank 0 or 1")
    if type(relay_enabled) is not bool:
        raise ValueError("relay_enabled must be boolean")
    if type(staging_chunks) is not int or not 0 < staging_chunks < 2**64 // CHUNK_BYTES:
        raise ValueError("Expected a positive, addressable staging chunk count")
    if (
        type(relay_depth) is not int
        or not 1 <= relay_depth <= staging_chunks // PROXY_WORKERS
    ):
        raise ValueError(
            "Expected positive depth and at least 8 * depth staging chunks"
        )
    if type(relay_metrics) is not bool:
        raise ValueError("relay_metrics must be boolean")
    limits = {}
    for name, value in (
        ("max_inflight_bytes", max_inflight_bytes),
        ("max_inflight_slots", max_inflight_slots),
    ):
        if value is not None:
            if type(value) is not int or not 0 < value < 2**64:
                raise ValueError(f"Expected a positive integer for {name}")
            limits[name] = value
    if not relay_enabled and (
        fixed_fraction is not None or no_feedback or no_backlog or no_ingress or limits
    ):
        raise ValueError("Relay options require --relay-enabled")
    rdma = {"enable": True, "device": {"gid_index": 0}, "enable_smart_scheduling": True}
    if rail_path is not None:
        if not Path(rail_path).is_absolute():
            raise ValueError("Expected an absolute relay rail path")
        rdma["relay_rail_path"] = str(rail_path)
    costs = read_profile(profile)
    if costs["version"] == 2 and (
        fixed_fraction is not None or no_feedback or no_backlog or no_ingress
    ):
        raise ValueError("Use a version 1 profile for fixed shares or ablations")
    if fixed_fraction is not None:
        if (
            type(fixed_fraction) not in (int, float)
            or not 0 <= fixed_fraction <= 1
            or not math.isfinite(fixed_fraction)
        ):
            raise ValueError("Expected fixed_fraction in [0,1]")
        costs["fixed_fraction"] = fixed_fraction
    if no_feedback:
        costs["feedback_weight"] = 0
    if no_backlog:
        costs["use_backlog"] = False
    if no_ingress:
        costs["use_ingress"] = False
    relay = {
        "relay_enabled": relay_enabled,
        "destination": rank,
        "via": rank + 2,
        "ingress_nic": RAILS[rank],
        "adaptive": {"bandwidth": costs, **limits},
    }
    return {
        "metadata_type": "p2p",
        "rpc_server_hostname": host,
        "log_level": "info",
        "metrics": {"enabled": False},
        "topology": {"rdma_whitelist": RAILS.copy()},
        "use_legacy_transport_selection": False,
        "enable_runtime_queue": False,
        "staging": {
            "relay_depth": relay_depth,
            "chunk_count": staging_chunks,
            "relay_metrics": relay_metrics,
        },
        "transports": {
            "rdma": rdma,
            "nvlink": {"enable": True},
            **{name: {"enable": False} for name in ("tcp", "hp_tcp", "gds", "shm")},
        },
        "policy": [
            {
                "name": "bandwidth-read",
                "segment_type": "memory",
                "same_machine": False,
                "local_memory": "cuda",
                "remote_memory": "cpu",
                "gpu_read_relay": relay,
            },
            {"name": "memory_default", "segment_type": "memory"},
        ],
    }


def storage_configuration(host):
    """RDMA-only holder. Reclaim stale connections across fresh reader processes."""
    if not host:
        raise ValueError("Expected a holder hostname")
    return {
        "metadata_type": "p2p",
        "rpc_server_hostname": host,
        "log_level": "info",
        "metrics": {"enabled": False},
        "topology": {"rdma_whitelist": RAILS.copy()},
        "transports": {
            "rdma": {
                "enable": True,
                "device": {"gid_index": 0},
                "endpoint": {"endpoint_store_cap": 24},
            },
            **{
                name: {"enable": False}
                for name in ("nvlink", "shm", "gds", "tcp", "hp_tcp")
            },
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("rank", choices=("0", "1", "holder"))
    parser.add_argument("--relay-enabled", action="store_true")
    parser.add_argument(
        "--relay-depth",
        type=int,
        default=1,
        help="Active relay READs per proxy worker (8 workers per engine)",
    )
    parser.add_argument(
        "--staging-chunks",
        type=int,
        default=DEFAULT_CHUNKS,
        help="4 MiB blocks per staging location (allow 16 * depth for large reads)",
    )
    parser.add_argument(
        "--relay-metrics",
        action="store_true",
        help="Collect queue, execution and two-hop timing diagnostics",
    )
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--fixed-fraction", type=float)
    parser.add_argument("--rail-path", type=Path)
    parser.add_argument("--no-feedback", action="store_true")
    parser.add_argument("--no-backlog", action="store_true")
    parser.add_argument("--no-ingress", action="store_true")
    parser.add_argument(
        "--max-inflight-bytes", type=int, help="Optional cap on admitted relay payload"
    )
    parser.add_argument(
        "--max-inflight-slots", type=int, help="Optional cap on logical relay slots"
    )
    try:
        opts = parser.parse_args()
        if opts.rank == "holder":
            if opts != parser.parse_args([opts.host, "holder"]):
                parser.error("Expected only hostname and holder")
            config = storage_configuration(opts.host)
        else:
            opts.rank = int(opts.rank)
            config = configuration(**vars(opts))
        print(json.dumps(config, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
