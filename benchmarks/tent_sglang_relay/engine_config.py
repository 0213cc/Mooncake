import argparse
import json


def configuration(host, instance, rank, arm, percent):
    if rank not in (0, 1) or not 0 <= percent <= 100:
        raise ValueError("Invalid TP rank or share")
    sender = instance == "A"
    primary, candidate = ("mlx5_4", "mlx5_6") if sender else ("mlx5_6", "mlx5_4")
    memory = {"segment_type": "memory", "transports": ["rdma"]}
    policies = []
    if not sender and arm in ("dual", "relay"):
        selected = dict(
            memory,
            name="alternate-ingress",
            devices=[candidate],
            remote_read_percent=percent,
            min_size=524288,
            same_machine=False,
            local_memory="cuda",
            remote_memory="cpu",
        )
        if arm == "relay":
            selected["gpu_read_relay"] = {"destination": rank, "via": rank + 2}
        policies.append(selected)
    policies.append(dict(memory, name="primary", devices=[primary]))
    return {
        "metadata_type": "p2p",
        "rpc_server_hostname": host,
        "log_level": "info",
        "metrics": {"enabled": False},
        "topology": {"rdma_whitelist": [primary, candidate]},
        "transports": {
            "rdma": {"enable": True, "device": {"gid_index": 0}},
            "nvlink": {"enable": True},
            **{name: {"enable": False} for name in ("tcp", "hp_tcp", "gds", "shm")},
        },
        "policy": policies,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("host")
    parser.add_argument("instance", choices=("A", "B"))
    parser.add_argument("rank", type=int)
    parser.add_argument("arm", choices=("single", "dual", "relay"))
    parser.add_argument("percent", type=int)
    args = parser.parse_args()
    print(json.dumps(configuration(**vars(args)), indent=2))
