import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from controller import Progress, summarize


SHARES = (0, 25, 50, 0, 75, 100, 0, 100, 75, 0, 50, 25, 0)


def gpu1_tx_kib():
    output = subprocess.check_output(
        ["nvidia-smi", "nvlink", "-i", "1", "-gt", "d"], text=True
    )
    values = re.findall(r"Link (\d+): Data Tx: (\d+) KiB", output)
    if not values or len({link for link, _ in values}) != len(values):
        raise ValueError("missing or duplicate GPU1 NVLink TX counters")
    return {link: int(count) for link, count in values}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("progress_log", type=Path)
    args = parser.parse_args()
    path = args.directory.resolve()
    config = json.loads(Path(os.environ["MC_TENT_CONF"]).read_text())
    devices = {rule["name"]: rule["devices"][0] for rule in config["policy"]}
    if (
        devices["direct4"] == devices["direct5"]
        or devices["relay5"] != devices["direct5"]
    ):
        raise ValueError(
            "expected distinct small/large NICs and a common large-read NIC"
        )
    with (path / "sweep.json").open("x") as stream:
        json.dump(
            {"shares": SHARES, "progress_windows": 2, "slowdown_guard": None}, stream
        )
        stream.write("\n")
    progress = Progress(args.progress_log)
    try:
        with (path / "nvlink.jsonl").open("x") as counters:
            for index, share in enumerate(SHARES):
                before = gpu1_tx_kib()
                row = summarize(
                    path,
                    "sweep",
                    "burst",
                    share,
                    0,
                    index,
                    progress,
                    reference=None,
                    terminate=float("inf"),
                    devices=(devices["direct4"], devices["direct5"]),
                )
                after = gpu1_tx_kib()
                if before.keys() != after.keys() or any(
                    after[key] < before[key] for key in before
                ):
                    raise ValueError("GPU1 NVLink TX counters changed or reset")
                print(
                    json.dumps(
                        {
                            "id": row["id"],
                            "links": len(before),
                            "tx_kib": sum(after.values()) - sum(before.values()),
                        }
                    ),
                    file=counters,
                    flush=True,
                )
    finally:
        progress.done.set()
        progress.thread.join(timeout=1)
        progress.stream.close()


if __name__ == "__main__":
    main()
