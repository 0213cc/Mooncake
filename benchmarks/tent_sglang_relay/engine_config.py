import argparse
import json


def configuration(host, devices, relay):
    memory = {"segment_type": "memory", "transports": ["rdma"]}
    remote = dict(memory, name="remote-page-layer", same_machine=False, min_size=524288)
    if relay:
        remote["gpu_read_relay"] = {"destination": 0, "via": 1}
    return {
        "metadata_type": "p2p",
        "rpc_server_hostname": host,
        "log_level": "info",
        "metrics": {"enabled": False},
        "topology": {"rdma_whitelist": devices.split(",")},
        "transports": {
            "rdma": {"enable": True, "device": {"gid_index": 0}},
            "nvlink": {"enable": True},
            **{name: {"enable": False} for name in ("tcp", "hp_tcp", "gds", "shm")},
        },
        "policy": [remote, dict(memory, name="memory")],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("host")
    parser.add_argument("devices")
    parser.add_argument("--relay", action="store_true")
    args = parser.parse_args()
    print(json.dumps(configuration(args.host, args.devices, args.relay), indent=2))
