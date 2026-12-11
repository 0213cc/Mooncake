import argparse
import json
import re
import time
from pathlib import Path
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
    retained = set()
    if args.keep_model_keys:
        prefix_model = args.model.replace("/", "-") + "_"
        warmed = {
            key
            for key in args.keep_model_keys.read_text().splitlines()
            if key.startswith(prefix_model)
        }
        if not warmed or not warmed.issubset(keys):
            raise ValueError("The warmed model snapshot is incomplete")
        retained = warmed.union(key for key in keys if not key.startswith(prefix_model))
        keys = [key for key in keys if key not in retained]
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
    remaining = set(get("get_all_keys").splitlines())
    if remaining != retained:
        raise RuntimeError("Unexpected keys after restoring the experiment master")
    print(json.dumps({"released_keys": len(keys), "remaining_keys": len(remaining)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("admin", "master", "host", "devices", "model"):
        parser.add_argument(name)
    parser.add_argument("segments", nargs=2)
    parser.add_argument("--keep-model-keys", type=Path)
    reset(parser.parse_args())
