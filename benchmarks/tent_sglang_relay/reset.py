import argparse
import json
import re
import time
from urllib.request import urlopen

from mooncake import _store


def reset(args):
    def get(path):
        with urlopen(f"http://{args.admin}/{path}", timeout=10) as response:
            return response.read().decode()

    segments = json.loads(get("get_segments_detail"))["segments"]
    if {entry["segment_name"] for entry in segments} != set(args.segments):
        raise ValueError("Unexpected segments on the experiment master")
    keys = get("get_all_keys").splitlines()
    prefix = re.escape(args.model.replace("/", "-"))
    allowed = re.compile(
        rf"(?:{prefix}_[0-9a-f]+_cp0_pp0_k|sglang_mooncake_store_warmup_key[0-9a-f]+)"
    )
    if any(not allowed.fullmatch(key) for key in keys):
        raise ValueError("Unexpected key on the experiment master")
    store = _store.MooncakeDistributedStore()
    if store.setup(
        args.host, "P2PHANDSHAKE", 0, 16 << 20, "rdma", args.devices, args.master
    ):
        raise RuntimeError("Could not connect to the experiment master")
    try:
        for offset in range(0, len(keys), 64):
            batch = keys[offset : offset + 64]
            for attempt in range(16):
                result = store.batch_remove(batch)
                batch = [
                    key for key, code in zip(batch, result, strict=True) if code != 0
                ]
                if not batch:
                    break
                time.sleep(1)
            if batch:
                raise RuntimeError(f"Could not release {len(batch)} objects")
    finally:
        store.close()
    if get("get_all_keys").splitlines():
        raise RuntimeError("The experiment master still has objects")
    print(json.dumps({"released_keys": len(keys), "remaining_keys": 0}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("admin", "master", "host", "devices", "model"):
        parser.add_argument(name)
    parser.add_argument("segments", nargs=2)
    reset(parser.parse_args())
