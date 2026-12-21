"""Run independent TENT reader processes in a shared monotonic time window."""

import argparse
import concurrent.futures
import ctypes
import functools
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from bandwidth_config import RAILS, configuration, read_profile

GIB = 1 << 30
NS = 1_000_000_000
PATHS = ("N", "F", "L", "V", "R", "N+F", "N+L", "N+R", "F+R", "D4")


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value) + "\n")
    tmp.replace(path)


def capture(*args):
    return subprocess.check_output(args, text=True, timeout=8)


def nic(device, lid=None):
    query = [os.environ.get("PERFQUERY", "perfquery"), "-x", "-C", device]
    if lid:
        query += [lid, "1"]
    data = capture(*query)
    found = dict(re.findall(r"^(\w+):\.+(\d+)$", data, re.M))
    result = {"rx": int(found["PortRcvData"]) * 4, "tx": int(found["PortXmitData"]) * 4}
    for key in (
        "PortRcvErrors",
        "PortXmitDiscards",
        "LinkDownedCounter",
        "LinkErrorRecoveryCounter",
    ):
        if key in found:
            result[key] = int(found[key])
    return result


def nvlinks():
    out = capture("nvidia-smi", "nvlink", "-gt", "d")
    groups = re.split(r"^GPU \d+: ", out, flags=re.M)[1:]
    require(len(groups) == 4, "expected four receiver GPUs")
    values = []
    for group in groups:
        item = {}
        for key in ("Tx", "Rx"):
            counters = re.findall(rf"Data {key}:\s+(\d+) KiB", group)
            require(counters, "missing NVLink counters")
            item[key.lower()] = 1024 * sum(map(int, counters))
        values.append(item)
    return values


def active_pids():
    return sorted(
        int(p)
        for p in capture(
            "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"
        ).split()
    )


@functools.lru_cache(maxsize=1)
def nvml_handles():
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    require(lib.nvmlInit_v2() == 0, "NVML setup failed")
    devices = []
    for i in range(4):
        handle = ctypes.c_void_p()
        require(
            lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(handle)) == 0,
            "NVML device enumeration failed",
        )
        devices.append(handle)
    return lib, devices


def pcie():
    """NVML reports a short throughput sample in KB/s, not a cumulative counter."""
    lib, devices = nvml_handles()
    result = []
    for device in devices:
        values = {}
        for i, name in enumerate(("tx", "rx")):
            value = ctypes.c_uint()
            require(
                lib.nvmlDeviceGetPcieThroughput(device, i, ctypes.byref(value)) == 0,
                "PCIe sample failed",
            )
            values[name] = value.value
        result.append(values)
    return result


def sample(pool, args):
    start = time.monotonic_ns()
    recv = [pool.submit(nic, name) for name in RAILS]
    send = [pool.submit(nic, name, lid) for name, lid in zip(RAILS, args.lids)]
    nv = pool.submit(nvlinks)
    pids = pool.submit(active_pids)
    clocks = pool.submit(
        capture,
        "nvidia-smi",
        "--query-gpu=index,utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu",
        "--format=csv,noheader,nounits",
    )
    row = dict(
        start=start,
        recv=[f.result() for f in recv],
        send=[f.result() for f in send],
        nv=nv.result(),
        pids=pids.result(),
        clocks=clocks.result().strip().splitlines(),
    )
    if args.pcie:
        row["pcie_kB_s"] = pcie()
    row["end"] = time.monotonic_ns()
    return row


def delta(row):
    before, after = row["before"], row["after"]
    return {
        key: after[key] - value
        for key, value in before.items()
        if key
        not in ("workers", "depth", "chunks", "metrics", "queued", "active", "peak")
    }


def check_switch(spec, row, enabled):
    trace = spec["switch"]
    samples = row["trace"]
    counts = row["shape_batches"]
    pattern = trace["pattern"]
    unit = spec["length"]
    require(
        len(counts) == len(pattern)
        and min(counts) > 0
        and sum(counts) == row["batches"]
        and sum(c * n * unit for c, (n, _) in zip(counts, pattern)) == row["bytes"],
        "trace payload mismatch",
    )
    d = delta(row)
    tick = NS // 10
    require(len(samples) == spec["measure_ns"] // tick, "missing trace bins")
    previous = (0, 0, 0, 0, 0)
    for index, sample in enumerate(samples, 1):
        t, submitted, planned, admitted, delivered = sample
        require(
            all(x >= y for x, y in zip(sample, previous))
            and (index == len(samples) or index * tick <= t < (index + 1) * tick)
            and submitted >= planned == admitted
            and submitted >= delivered
            and submitted - delivered <= spec["n"] * spec["w"] * unit
            and all(v % unit == 0 for v in sample[1:]),
            "invalid trace sample",
        )
        previous = sample
    require(
        t == row["end"] - row["t0"]
        and submitted == delivered == row["bytes"]
        and planned == d.get("planned", 0)
        and (enabled or not admitted),
        "trace end mismatch",
    )
    if spec["arm"] == "fixed":
        expected = 0
        for c, (n, _) in zip(counts, pattern):
            k = min(range(n + 1), key=lambda x: abs(x - n * spec["fraction"]))
            expected += c * k * unit
        require(admitted == expected, "fixed trace share mismatch")


def validate(spec, row, cfg):
    n = spec["n"]
    length = spec["length"]
    count = row["batches"]
    before, after = row["before"], row["after"]
    # Preflight uses the maximum shape for every slot, before any switches.
    switching = "switch" in spec and "rank" in row
    if not switching:
        require(row["bytes"] == count * n * length and count >= spec["w"], "bad count")
    # In path diagnostics the R stream alone participates in the relay
    # decision. Verify all streams, including the direct/local companion.
    if "path" in spec:
        flows = row["flows"]
        require([f["path"] for f in flows] == spec["flows"], "wrong path")
        require(
            all(
                f["bytes"] == f["batches"] * n * length and f["batches"] >= spec["w"]
                for f in flows
            ),
            "bad path count",
        )
        require(sum(f["batches"] for f in flows) == count, "path total")
        if "R" in spec["flows"]:
            flow = next(f for f in flows if f["path"] == "R")
            count = flow["batches"]
    relay = next(
        (p["gpu_read_relay"] for p in cfg["policy"] if "gpu_read_relay" in p),
        {"relay_enabled": False},
    )
    if switching:
        check_switch(spec, row, relay["relay_enabled"])
    if not relay["relay_enabled"]:
        require(not before and not after, "unexpected relay on direct arm")
        return
    staging = cfg["staging"]
    for s in (before, after):
        require(
            s
            and (s["workers"], s["depth"], s["chunks"], s["metrics"])
            == (8, spec["p"], spec["chunks"], spec["metrics"]),
            "effective depth mismatch",
        )
        require(not s["active"] and not s["queued"], "undrained window")
        require(
            s["peak"] <= spec.get("assigned_workers", 8) * staging["relay_depth"],
            "execution exceeded window",
        )
    d = delta(row)
    require(
        d["groups"] == count
        and d["eligible"] == (row["bytes"] if switching else count * n * length),
        f"eligibility {d}",
    )
    require(not d["unavailable"] and not d["failed"], f"unavailable or failed {d}")
    if spec["arm"] == "limited":
        require(
            d["limited"] and 0 < d["completed"] < row["bytes"],
            f"expected truncation {d}",
        )
        return
    require(not d["limited"], f"limited window {d}")
    require(d["planned"] == d["admitted"] == d["completed"], f"route fallback {d}")
    if spec["arm"] == "fixed" and not switching:
        k = spec["k"]
        if "ks" in spec:
            # Preflight has no rank field. The file's rank is tied to the
            # config at launch. Timed output also identifies its rank.
            rank = relay["destination"]
            require(row.get("rank", rank) == rank, "result and route rank disagree")
            k = spec["ks"][rank]
        expected = spec.get("relay_bytes", k * length) * count
        require(
            d["completed"] == expected and not d["feedback"], f"expected {expected} {d}"
        )
        if spec["metrics"] and not spec["merge"]:
            require(d["started"] == count * k, f"unexpected executed count {d}")
    require(d["completed"] <= row["bytes"], "relay bytes exceed total")


def expand(case):
    s = dict(
        n=48,
        length=589824,
        w=4,
        p=1,
        chunks=128,
        arm="fixed",
        metrics=False,
        merge=False,
        ranks=[0, 1],
        seed=0,
        warm_s=5,
        seconds=15,
        sample=True,
    )
    s.update(case)
    if "assigned_workers" in s:
        require(
            type(s["assigned_workers"]) is int
            and 1 <= s["assigned_workers"] <= 8
            and "path" not in s
            and s["arm"] == "fixed"
            and not s["merge"],
            "bad worker control",
        )
    if "path" in s:
        path = s["path"]
        require(path in PATHS, "unknown diagnostic route")
        s["flows"] = ["D", "D"] if path == "D4" else path.split("+")
        require("ks" not in s and not s["merge"], "incompatible path shape")
        require(path != "V" or s["n"] == 1, "V takes one contiguous read")
        s["arm"] = "fixed" if "R" in s["flows"] else "shared"
        s["k"] = s["n"] if s["arm"] == "fixed" else 0
    if "ks" in s:
        require(
            s["arm"] == "fixed"
            and s["ranks"] == [0, 1]
            and len(s["ks"]) == 2
            and all(type(k) is int and 0 <= k <= s["n"] for k in s["ks"]),
            "invalid rank-specific split",
        )
    s.setdefault("k", s["n"] if s["arm"] not in ("direct", "shared") else 0)
    require(
        all(
            type(s[k]) is int and s[k] > 0 for k in ("n", "length", "w", "p", "chunks")
        ),
        "invalid read shape",
    )
    require(
        type(s["k"]) is int and (s["k"] == 0 or s["arm"] not in ("direct", "shared")),
        "unexpected k",
    )

    require(
        s["arm"] in ("fixed", "direct", "shared", "model", "calibrated", "limited"),
        "unknown arm",
    )
    require(
        ("profile" in s) == (s["arm"] == "calibrated"),
        "only the calibrated arm takes an embedded profile",
    )
    if "profile" in s:
        require(isinstance(s["profile"], dict), "expected frozen parameters")
        read_profile(s["profile"])
    if "switch" in s:
        t = s["switch"]
        require(
            t["pattern"] == [[16, 1], [48, 4], [32, 1], [16, 4], [48, 1], [32, 4]]
            and t["shift"] in (0, 3)
            and t["point"] in ("direct", "shared", "model", "constant", "single", "two")
            and type(t["step_s"]) is int
            and 1 <= t["step_s"] <= 30
            and s["seconds"] > 0
            and s["seconds"] % (6 * t["step_s"]) == 0
            and (s["n"], s["length"], s["w"], s["ranks"]) == (48, 589824, 4, [0, 1])
            and not s["merge"]
            and not s["metrics"]
            and not {"ks", "path", "assigned_workers"}.intersection(s),
            "invalid switching plan",
        )
    require(s["ranks"] in ([0], [1], [0, 1]), "bad ranks")
    require(
        0 <= s["k"] <= s["n"] and s["seconds"] >= 0 and s["warm_s"] >= 0, "bad spec"
    )
    s.update(warm_ns=round(s["warm_s"] * NS), measure_ns=round(s["seconds"] * NS))
    return s


def config_for(s, host, rank, rail):
    arm = s["arm"]
    overrides = (
        dict(max_inflight_bytes=18 << 20, max_inflight_slots=32)
        if arm == "limited"
        else {}
    )
    fixed = arm in ("fixed", "limited")
    if arm == "calibrated":
        overrides["profile"] = s["profile"]
    k = s["ks"][rank] if "ks" in s else s["k"]
    cfg = configuration(
        host,
        rank,
        relay_depth=s["p"],
        staging_chunks=s["chunks"],
        relay_metrics=s["metrics"],
        rail_path=rail if arm != "direct" else None,
        relay_enabled=arm not in ("direct", "shared"),
        no_feedback=fixed,
        fixed_fraction=s.get("fraction", k / s["n"]) if fixed else None,
        **overrides,
    )
    if "path" in s:
        # Bind explicit policies only for the path controls. The normal reader
        # leaves policy selection to TENT and always permits all four NICs.
        rules = []
        for path in dict.fromkeys(s["flows"]):
            if path == "R":
                rule = dict(cfg["policy"][0], name="R")
            else:
                rule = dict(
                    name=path,
                    segment_type="memory",
                    transports=["nvlink" if path == "V" else "rdma"],
                )
                if path in ("N", "F", "L"):
                    rule["devices"] = [RAILS[rank + (2 if path == "N" else 0)]]
            rules.append(rule)
        cfg["policy"] = rules + [cfg["policy"][-1]]
    # A failed physical transfer must not be hidden by a successful failover.
    cfg["max_failover_attempts"] = 0
    return cfg


def wait_for(run, jobs, phase, timeout=120):
    deadline = time.monotonic() + timeout
    while True:
        pending = []
        for rank, job in jobs.items():
            if (run / f"{phase}{rank}.ready").exists():
                continue
            require(job.poll() is None, f"rank {rank} stopped before {phase}")
            pending.append(rank)
        if not pending:
            return
        require(time.monotonic() < deadline, f"timeout waiting for {phase} {pending}")
        time.sleep(0.005)


def release(run, phase):
    t0 = time.monotonic_ns() + 150_000_000
    save(run / f"{phase}.json", dict(ns=t0))
    return t0


def pin(job, cpus):
    # The RDMA workers may have widened affinity during engine startup.
    for task in Path(f"/proc/{job.pid}/task").iterdir():
        try:
            os.sched_setaffinity(int(task.name), cpus)
        except ProcessLookupError:
            pass


def check_transport(log, host, port):
    if port is not None:
        require(
            f"Transfer Engine {host}:{port} started successfully" in log,
            "reader RPC port mismatch",
        )
    require(
        not re.search(
            r"^E\d{8} |failed to (share|map)|disabling.*relay|retrying|failover attempt"
            r"|Detected error WQE|Rail paused:|fallback device selection for slice"
            r"|Endpoint failed|transport retry counter exceeded",
            log,
            re.M | re.I,
        ),
        "transport error",
    )


def execute(args, spec, run, pool, rail):
    save(run / "plan.json", spec)
    require(not active_pids(), "unexpected GPU client before window")
    jobs, configs, telemetry = {}, {}, []
    ranks = spec["ranks"]
    try:
        env = os.environ.copy()
        if "assigned_workers" in spec:
            env["TENT_BENCH_WORKERS"] = str(spec["assigned_workers"])
        else:
            env.pop("TENT_BENCH_WORKERS", None)
        for rank in ranks:
            cfg = config_for(spec, args.host, rank, rail)
            if args.reader_port_base is not None:
                # Reuse peer identities across short-lived reader processes.
                cfg["rpc_server_port"] = args.reader_port_base + rank
            save(run / f"config{rank}.json", cfg)
            configs[rank] = cfg
            with (run / f"rank{rank}.log").open("w") as log:
                jobs[rank] = subprocess.Popen(
                    [
                        "taskset",
                        "-c",
                        args.cpus[rank],
                        args.bench,
                        "read",
                        run,
                        str(rank),
                        args.source,
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        wait_for(run, jobs, "warm" if spec["warm_ns"] else "measure")
        for rank, job in jobs.items():
            validate(spec, load(run / f"preflight{rank}.json"), configs[rank])
            lo, hi = map(int, args.cpus[rank].split("-"))
            pin(job, set(range(lo, hi + 1)))
        if spec["warm_ns"]:
            release(run, "warm")
            wait_for(run, jobs, "measure", spec["warm_s"] + 120)
        if spec["sample"]:
            telemetry.append(sample(pool, args))
        t0 = release(run, "measure")
        if spec["sample"]:
            for sec in range(1, int(spec["seconds"])):
                time.sleep(max(0, (t0 + sec * NS - time.monotonic_ns()) / NS))
                telemetry.append(sample(pool, args))
        wait_for(run, jobs, "done", spec["seconds"] + 60)
        if spec["sample"]:
            telemetry.append(sample(pool, args))
            save(run / "telemetry.json", telemetry)
            expected = {j.pid for j in jobs.values()}
            for event in telemetry:
                require(set(event["pids"]) <= expected, "unexpected GPU process")
        rows = []
        for rank, job in jobs.items():
            require(job.wait(timeout=60) == 0, f"reader {rank} failed")
            row = load(run / f"rank{rank}.json")
            validate(spec, row, configs[rank])
            require(row["t0"] == t0 and row["verified"], "barrier/verification error")
            require(0 <= row["start"] - t0 <= 1_000_000, "late start")
            log = (run / f"rank{rank}.log").read_text()
            if "assigned_workers" in spec:
                require(
                    f"TENT benchmark relay workers {spec['assigned_workers']}\n" in log,
                    "wrong worker-control library",
                )
                row["assigned_workers"] = spec["assigned_workers"]
            check_transport(log, args.host, configs[rank].get("rpc_server_port"))
            rows.append(row)
        elapsed = (max(r["end"] for r in rows) - t0) / NS
        rate = sum(r["bytes"] for r in rows) / GIB / elapsed
        result = dict(
            name=run.name,
            spec=spec,
            seconds=elapsed,
            gib_s=rate,
            ranks=rows,
            telemetry=telemetry,
        )
        save(run / "result.json", result)
        return result
    finally:
        for job in jobs.values():
            if job.poll() is None:
                job.terminate()
                try:
                    job.wait(8)
                except subprocess.TimeoutExpired:
                    job.kill()
                    job.wait()


def run_plan(args):
    cases = load(args.plan)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        for index, case in enumerate(cases):
            spec = expand(case)
            name = f"{index:04d}"
            path = root / name
            if (path / "result.json").is_file():
                require(load(path / "result.json")["spec"] == spec, "resume mismatch")
                continue
            if path.exists():
                path.rename(root / (name + ".invalid-" + str(time.time_ns())))
            path.mkdir()
            with tempfile.TemporaryDirectory(
                dir="/dev/shm", prefix="tent-rank-"
            ) as shm:
                result = execute(args, spec, path, pool, Path(shm) / "rails")
            print(
                name,
                spec["ranks"],
                spec.get("path", spec["arm"]),
                "n",
                spec["n"],
                "w",
                spec["w"],
                "p",
                spec["p"],
                "k",
                spec.get("ks", spec["k"]),
                "metrics",
                int(spec["metrics"]),
                "GiB/s",
                round(result["gib_s"], 3),
                "peak",
                [r["after"].get("peak", 0) for r in result["ranks"]],
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path)
    parser.add_argument("host")
    parser.add_argument("source", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--pcie", action="store_true", help="Sample PCIe throughput using NVML"
    )
    parser.add_argument("--cpus", nargs=2, default=["50-69", "72-91"])
    parser.add_argument(
        "--reader-port-base", type=int, help="Reuse base + rank RPC port across windows"
    )
    parser.add_argument(
        "--lids", nargs=4, required=True, help="Storage LIDs for mlx5_4 through mlx5_7"
    )
    args = parser.parse_args()
    if args.reader_port_base is not None and not 1 <= args.reader_port_base <= 65534:
        parser.error("--reader-port-base must leave room for two valid ports")
    run_plan(args)
