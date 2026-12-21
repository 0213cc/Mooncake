"""Keep the frozen four-port configuration, except for the copy-path control."""

import json
import os
import subprocess
import sys


def amend(config, mode, original):
    enabled = config["policy"][0]["gpu_read_relay"]["relay_enabled"]
    if mode not in ("direct", "relay", "ready") or enabled != (mode != "direct"):
        raise ValueError("Relay policy and copy mode disagree")
    if original:
        if mode == "ready":
            raise ValueError("The original build does not support the new path")
        return config
    config["transports"]["nvlink"]["relay_rdma_ready"] = mode == "ready"
    return config


if __name__ == "__main__":
    original = os.environ["ORIGINAL_CONFIG"]
    data = subprocess.check_output([sys.executable, original, *sys.argv[1:]])
    config = amend(
        json.loads(data), os.environ["COPY_MODE"], os.environ["ORIGINAL_BUILD"] == "1"
    )
    print(json.dumps(config, indent=2, allow_nan=False))
