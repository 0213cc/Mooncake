import argparse
import json
import math
import os
from pathlib import Path


LEGACY_ARMS = ("single", "dual", "relay")
PROFILE_ARMS = ("four-offline", "four-queue")
FOUR_NIC_ARMS = ("four-direct", "four-split", "four-adaptive", *PROFILE_ARMS)
ARMS = ("native", "native-single", "manual", *FOUR_NIC_ARMS, *LEGACY_ARMS)
DEFAULT_MARGIN_US = 700
DEFAULT_RELAY_BANDWIDTH_GIBS = 12
MAX_PROFILE_PAGES = 65536 // 512


def profile_settings(profile, adjust):
    fields = {
        "version",
        "page_bytes",
        "direct_us",
        "shared_us",
        "relay_us",
        "initial_reads",
    }
    if not isinstance(profile, dict) or set(profile) != fields:
        raise ValueError("Expected an offline queue-profile.json")
    if (
        type(profile["version"]) is not int
        or profile["version"] != 1
        or type(profile["page_bytes"]) is not int
        or profile["page_bytes"] != 589824
    ):
        raise ValueError("Wrong queue profile version or layer size")
    costs = [profile[key] for key in ("direct_us", "shared_us", "relay_us")]
    if (
        not all(
            type(cost) in (int, float) and math.isfinite(cost * (2**64 - 1))
            for cost in costs
        )
        or not 0 <= profile["shared_us"] < profile["direct_us"]
        or profile["relay_us"] <= 0
    ):
        raise ValueError("Invalid queue profile service costs")
    counts = profile["initial_reads"]
    if not isinstance(counts, list) or len(counts) != MAX_PROFILE_PAGES + 1:
        raise ValueError(
            f"Expected offline relay counts for pages 0..{MAX_PROFILE_PAGES}"
        )
    if any(
        type(count) is not int
        or not 0 <= count <= (min(32, pages - 1) if pages >= 16 else 0)
        for pages, count in enumerate(counts)
    ):
        raise ValueError("Invalid offline relay counts")
    return dict(
        enabled=True,
        max_inflight_bytes=18 << 20,
        max_inflight_slots=32,
        queue_profile=dict(profile, adjust=adjust),
    )


def configuration(
    host,
    instance,
    rank,
    arm,
    percent,
    margin_us=DEFAULT_MARGIN_US,
    relay_bandwidth_gibs=DEFAULT_RELAY_BANDWIDTH_GIBS,
    queue_profile=None,
):
    if instance not in ("A", "B") or arm not in ARMS:
        raise ValueError("Invalid instance or arm")
    if rank not in (0, 1) or not 0 <= percent <= 100:
        raise ValueError("Invalid TP rank or share")
    if arm in ("four-adaptive", *PROFILE_ARMS) and percent:
        raise ValueError("Adaptive relay requires a zero fixed share")
    if arm in PROFILE_ARMS:
        if (
            margin_us != DEFAULT_MARGIN_US
            or relay_bandwidth_gibs != DEFAULT_RELAY_BANDWIDTH_GIBS
        ):
            raise ValueError(
                "Offline profile cannot use legacy bandwidth or margin overrides"
            )
        adaptive = profile_settings(queue_profile, arm == "four-queue")
    elif queue_profile is not None:
        raise ValueError("Queue profile supplied for an incompatible arm")
    if arm == "four-adaptive" and margin_us < 0:
        raise ValueError("Adaptive relay requires a non-negative margin")
    if arm == "four-adaptive":
        bandwidth = relay_bandwidth_gibs * (1 << 30)
        if not math.isfinite(bandwidth) or bandwidth < 1:
            raise ValueError("Adaptive relay requires at least one byte per second")
        adaptive = dict(
            enabled=True,
            direct_bandwidth_bytes_per_sec=12 << 30,
            relay_bandwidth_bytes_per_sec=int(bandwidth),
            startup_latency_us=150,
            max_inflight_bytes=18 << 20,
            max_inflight_slots=32,
            margin_us=margin_us,
        )
    sender = instance == "A"
    primary, candidate = ("mlx5_4", "mlx5_6") if sender else ("mlx5_6", "mlx5_4")
    memory = {"segment_type": "memory", "transports": ["rdma"]}
    policies = []
    if not sender and (arm in ("dual", "relay") or (arm == "manual" and percent)):
        selected = dict(
            segment_type="memory",
            name="alternate-ingress",
            remote_read_percent=percent,
            min_size=512 << 10,
            same_machine=False,
            local_memory="cuda",
            remote_memory="cpu",
        )
        if arm in LEGACY_ARMS:
            selected.update(memory, devices=[candidate])
        if arm in ("manual", "relay"):
            hop = {"destination": rank, "via": rank + 2}
            if arm == "manual":
                hop["ingress_nic"] = candidate
            selected["gpu_read_relay"] = hop
        policies.append(selected)
    if arm in LEGACY_ARMS:
        policies.append(dict(memory, name="primary", devices=[primary]))
    elif policies:
        policies.append({"name": "memory_default", "segment_type": "memory"})
    nics = [primary] if arm == "native-single" and not sender else [primary, candidate]
    if arm in FOUR_NIC_ARMS:
        direct = ["mlx5_6", "mlx5_7"]
        donor = ["mlx5_4", "mlx5_5"]
        nics = donor + direct
        if arm != "four-direct" and not sender:
            remote_read = dict(
                segment_type="memory",
                same_machine=False,
                local_memory="cuda",
                remote_memory="cpu",
            )
            if arm != "four-split":
                policies.append(
                    dict(
                        remote_read,
                        name="adaptive-donor-ingress",
                        min_size=512 << 10,
                        gpu_read_relay={
                            "destination": rank,
                            "via": rank + 2,
                            "ingress_nic": donor[rank],
                            "adaptive": adaptive,
                        },
                    )
                )
            elif percent:
                policies.append(
                    dict(
                        remote_read,
                        name="donor-ingress",
                        devices=direct,
                        remote_read_percent=percent,
                        min_size=512 << 10,
                        gpu_read_relay=dict(
                            destination=rank, via=rank + 2, ingress_nic=donor[rank]
                        ),
                    )
                )
            default = dict(name="memory_default", segment_type="memory")
            if arm == "four-split":
                default["devices"] = direct
            policies.append(default)
    return {
        "metadata_type": "p2p",
        "rpc_server_hostname": host,
        "log_level": "info",
        "metrics": {"enabled": False},
        "topology": {"rdma_whitelist": nics},
        "transports": {
            "rdma": {"enable": True, "device": {"gid_index": 0}},
            "nvlink": {"enable": True},
            **{name: {"enable": False} for name in ("tcp", "hp_tcp", "gds", "shm")},
        },
        **({"policy": policies} if policies else {}),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("host")
    parser.add_argument("instance", choices=("A", "B"))
    parser.add_argument("rank", type=int)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("percent", type=int)
    parser.add_argument("--queue-profile", type=Path)
    parser.add_argument(
        "--margin-us",
        type=int,
        default=os.environ.get("RELAY_MARGIN_US", DEFAULT_MARGIN_US),
    )
    parser.add_argument(
        "--relay-bandwidth-gibs",
        type=float,
        default=os.environ.get("RELAY_BANDWIDTH_GIBS", DEFAULT_RELAY_BANDWIDTH_GIBS),
    )
    args = parser.parse_args()
    if args.queue_profile is not None:
        args.queue_profile = json.loads(args.queue_profile.read_text())
    print(json.dumps(configuration(**vars(args)), indent=2))
