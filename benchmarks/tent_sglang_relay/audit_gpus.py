import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def audit(args):
    groups = {int((args.directory / f"{side}.pid").read_text()) for side in ("A", "B")}
    with (args.directory / "gpu-audit.jsonl").open("x", buffering=1) as stream:
        while not (args.directory / "audit.stop").exists():
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=gpu_uuid,pid",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            rows = []
            for line in output.splitlines():
                gpu, value = line.split(", ")
                pid = int(value)
                try:
                    known = pid == args.holder_pid or os.getpgid(pid) in groups
                except ProcessLookupError:
                    known = False
                rows.append((gpu, pid, known))
            print(json.dumps({"ns": time.time_ns(), "processes": rows}), file=stream)
            time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("holder_pid", type=int)
    audit(parser.parse_args())
