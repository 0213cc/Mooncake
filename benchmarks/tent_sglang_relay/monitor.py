import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen


def command(*args, env=None):
    return subprocess.check_output(args, text=True, timeout=8, env=env)


def perfquery_environment():
    library_path = os.environ.get("PERFQUERY_LD_LIBRARY_PATH")
    if not library_path:
        return None
    environment = os.environ.copy()
    current = environment.get("LD_LIBRARY_PATH")
    environment["LD_LIBRARY_PATH"] = library_path + (
        os.pathsep + current if current else ""
    )
    return environment


def metrics(port):
    names = ("num_running_reqs", "num_queue_reqs", "num_requests_total")
    result = dict.fromkeys(names, 0)
    seen = set()
    with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
        for line in response.read().decode().splitlines():
            match = re.fullmatch(r"sglang:(\w+)\{(.*)\} (\S+)", line)
            if match and match[1] in result:
                result[match[1]] += float(match[3])
                seen.add(match[1])
    if seen != set(names):
        raise ValueError(f"Missing metrics on {port}: {set(names) - seen}")
    return result


def nic_bytes(nic):
    counters = command(
        os.environ.get("PERFQUERY", "perfquery"),
        "-x",
        "-C",
        nic,
        env=perfquery_environment(),
    )
    return {
        field: 4 * int(re.search(rf"^{field}:\.+(\d+)$", counters, re.M)[1])
        for field in ("PortRcvData", "PortXmitData")
    }


def donor_tx(gpu):
    output = command("nvidia-smi", "nvlink", "-i", str(gpu), "-gt", "d")
    values = re.findall(r"Data Tx:\s+(\d+) KiB", output)
    if not values:
        raise ValueError(f"No NVLink counters for GPU {gpu}")
    return 1024 * sum(map(int, values))


def sample(args):
    result = {"ns": time.time_ns()}
    result["nic"] = {nic: nic_bytes(nic) for nic in args.nics}
    result["donor_tx"] = [donor_tx(gpu) for gpu in (0, 1)]
    result["servers"] = {name: metrics(port) for name, port in zip("AB", args.ports)}
    result["apps"] = []
    apps = command(
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader,nounits",
    )
    for line in apps.splitlines():
        gpu, number = line.split(", ")
        pid = int(number)
        result["apps"].append([gpu, pid, os.getpgid(pid)])
    result["end_ns"] = time.time_ns()
    return result


def monitor(args):
    with (args.directory / f"{args.label}-monitor.jsonl").open(
        "x", buffering=1
    ) as stream:
        while True:
            started = time.monotonic()
            print(json.dumps(sample(args)), file=stream)
            if (args.directory / f"{args.label}.stop").exists():
                return
            time.sleep(max(0, 1 - (time.monotonic() - started)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("label")
    parser.add_argument("--ports", type=int, nargs=2, required=True)
    parser.add_argument("--nics", nargs="+", default=["mlx5_6", "mlx5_4"])
    monitor(parser.parse_args())
