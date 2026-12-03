import argparse
import json
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("file", type=Path)
parser.add_argument("host")
parser.add_argument("direct_nic")
parser.add_argument("candidate_nic")
args = parser.parse_args()
policies = []
for name, device in [
    ("direct4", args.direct_nic),
    ("direct5", args.candidate_nic),
    ("relay5", args.candidate_nic),
]:
    rule = dict(name=name, segment_type="memory", transports=["rdma"], devices=[device])
    if name == "relay5":
        rule["gpu_read_relay"] = {"destination": 0, "via": 1}
    policies.append(rule)
config = dict(
    log_level="info",
    metadata_type="p2p",
    rpc_server_hostname=args.host,
    metrics={"enabled": False},
    topology={"rdma_whitelist": [args.direct_nic, args.candidate_nic]},
    transports={
        "rdma": {"enable": True, "device": {"gid_index": 0}},
        "nvlink": {"enable": True},
        "tcp": {"enable": False},
        "hp_tcp": {"enable": False},
        "gds": {"enable": False},
        "shm": {"enable": False},
    },
    policy=policies,
)
args.file.write_text(json.dumps(config, indent=2) + "\n")
