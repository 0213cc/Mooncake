import argparse
import json


LEGACY_ARMS = ("single", "dual", "relay")
FOUR_NIC_ARMS = ("four-direct", "four-split")
ARMS = ("native", "native-single", "manual", *FOUR_NIC_ARMS, *LEGACY_ARMS)


def configuration(host, instance, rank, arm, percent):
    if instance not in ("A", "B") or arm not in ARMS:
        raise ValueError("Invalid instance or arm")
    if rank not in (0, 1) or not 0 <= percent <= 100:
        raise ValueError("Invalid TP rank or share")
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
        if arm == "four-split" and not sender:
            remote_read = dict(
                segment_type="memory",
                same_machine=False,
                local_memory="cuda",
                remote_memory="cpu",
                devices=direct,
            )
            if percent:
                policies.append(
                    dict(
                        remote_read,
                        name="donor-ingress",
                        remote_read_percent=percent,
                        min_size=512 << 10,
                        gpu_read_relay=dict(
                            destination=rank, via=rank + 2, ingress_nic=donor[rank]
                        ),
                    )
                )
            policies.append(
                dict(name="memory_default", segment_type="memory", devices=direct)
            )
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
    args = parser.parse_args()
    print(json.dumps(configuration(**vars(args)), indent=2))
