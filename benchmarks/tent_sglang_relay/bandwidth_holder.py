"""Log Store host memory and RDMA objects during repeated SGLang restarts."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

DEVICES = tuple(f"mlx5_{i}" for i in range(4, 8))


def measure(proc, cgroup, devices):
    totals = {d["ifname"]: d for d in devices}
    status = dict(r.split(":", 1) for r in (proc / "status").read_text().splitlines())
    events = dict(
        r.split() for r in (cgroup / "memory.events").read_text().splitlines()
    )

    def size(k):
        n, unit = status[k].split()
        if unit != "kB":
            raise ValueError("Expected /proc sizes in KiB")
        return int(n) * 1024

    return dict(
        cgroup_bytes=int((cgroup / "memory.current").read_text()),
        limit_bytes=int((cgroup / "memory.max").read_text()),
        oom_kill=int(events["oom_kill"]),
        rss_bytes=size("VmRSS"),
        **{
            f"{name}_{key}": int(totals[name][key])
            for name in DEVICES
            for key in ("qp", "mr")
        },
    )


def sample(pid, output):
    proc = Path("/proc") / str(pid)
    argv = (proc / "cmdline").read_bytes()
    if b"segments.py" not in argv.split(b"\0"):
        raise ValueError("Expected a Store holder")
    with output.open("x", newline="", buffering=1) as f:
        writer = None
        while proc.exists():
            try:
                if (proc / "cmdline").read_bytes() != argv:
                    break
                info = subprocess.check_output(
                    ["rdma", "-j", "resource", "show"], timeout=5
                )
                values = measure(proc, Path("/sys/fs/cgroup"), json.loads(info))
            except (FileNotFoundError, ProcessLookupError):
                if proc.exists():
                    raise
                break
            data = dict(utc_ns=time.time_ns(), **values)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(data), lineterminator="\n")
                writer.writeheader()
            writer.writerow(data)
            time.sleep(30)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pid", type=int)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    sample(args.pid, args.output)
