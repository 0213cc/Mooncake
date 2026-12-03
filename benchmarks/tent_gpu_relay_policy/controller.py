import argparse
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import threading
import time


class Progress:
    def __init__(self, path):
        self.records = []
        self.stream = path.open()
        self.stream.seek(0, 2)
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self):
        while not self.done.is_set():
            line = self.stream.readline()
            if not line:
                self.done.wait(0.015)
                continue
            found = re.search(r"gpu=1 execution=cuda-graph replays=(\d+)", line)
            if found:
                self.records.append((time.monotonic(), int(found[1])))

    def event(self, deadline=45):
        initial = len(self.records)
        until = time.monotonic() + deadline
        while len(self.records) == initial:
            if time.monotonic() >= until:
                raise RuntimeError("stale GPU1 task progress")
            time.sleep(0.02)
        return self.records[-1]


def observe_without_reader(path, progress):
    samples = [progress.event() for _ in range(5)]
    for previous, current in zip(samples, samples[1:]):
        if not 25 < current[0] - previous[0] < 38 or current[1] <= previous[1]:
            raise RuntimeError("invalid GPU1 replay interval")
    with (path / "post-traffic.json").open("x") as output:
        print(json.dumps({"progress": samples}), file=output)


def summarize(
    path,
    phase,
    profile,
    request_fraction,
    seed,
    paired_id,
    progress,
    reference,
    terminate,
    devices,
):
    run_id = f"{phase}-{paired_id}-{profile}-{request_fraction:03d}-{seed}"
    stop = path / (run_id + ".stop")
    if stop.exists() or (path / (run_id + ".json")).exists():
        raise ValueError(f"existing run {run_id}")
    command = [
        str(path / "reader"),
        str(path / "objects.json"),
        profile,
        str(request_fraction),
        "103",
        str(stop),
    ]
    prime_relay = phase == "control-primed"
    if prime_relay:
        command.append("prime-relay")
    with (path / (run_id + ".stderr")).open("w") as stderr:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=stderr, text=True
        )
        try:
            begin = process.stdout.readline()
            if not begin.startswith("BEGIN "):
                raise RuntimeError(f"reader failed to start: {run_id}")
            start = progress.event()
            samples = [start]
            delays = []
            interrupted = False
            for _ in range(2):
                now = progress.event()
                previous = samples[-1]
                interval = now[0] - previous[0]
                if not 25 < interval < 38 or now[1] <= previous[1]:
                    raise RuntimeError("invalid GPU1 replay interval")
                speed = (now[1] - previous[1]) / interval
                samples.append(now)
                if reference:
                    delays.append(reference / speed - 1)
                if (
                    (request_fraction or prime_relay)
                    and delays
                    and delays[-1] > terminate
                ):
                    interrupted = True
                    break
            stop.touch()
            end, output = process.stdout.readline(), process.stdout.readline()
            if not end.startswith("END") or process.wait(timeout=15) != 0:
                raise RuntimeError(f"reader failed: {run_id}")
            data = json.loads(output)
        finally:
            if process.poll() is None:
                stop.touch()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=10)
    raw = dict(
        id=run_id,
        phase=phase,
        profile=profile,
        fraction=request_fraction,
        pair=paired_id,
        progress=samples,
        reference=reference,
        interrupted=interrupted,
        measurement=data,
    )
    (path / (run_id + ".json")).write_text(json.dumps(raw) + "\n")
    row = measurement_row(raw, *devices)
    with (path / "sessions.jsonl").open("a") as stream:
        print(json.dumps(row), file=stream)
    print(json.dumps(row), flush=True)
    return row


def measurement_row(raw, small_nic, large_nic):
    samples = raw["progress"]
    data = raw["measurement"]
    duration = data["seconds"]
    total = sum(lane["bytes"] for lane in data["lanes"])
    relay = sum(lane["relay_bytes"] for lane in data["lanes"])

    def latency(group, quantile):
        counts = [
            sum(bins)
            for bins in zip(*(lane["hist_us4"] for lane in data["lanes"][group::2]))
        ]
        sample_count = sum(counts)
        if sample_count == 0:
            raise ValueError("no completed latency samples")
        threshold = sample_count * quantile
        cumulative = 0
        for index, count in enumerate(counts):
            cumulative += count
            if cumulative >= threshold:
                return (index + 1) * 4
        raise ValueError("empty histogram")

    goodput = total / duration / 2**30
    speed = (samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0])
    trace = data["trace"][1:-1]
    return dict(
        id=raw["id"],
        phase=raw["phase"],
        pair=raw["pair"],
        profile=raw["profile"],
        fraction=raw["fraction"],
        seconds=duration,
        windows=len(samples) - 1,
        replays_per_second=speed,
        gib_s=goodput,
        relay_gib_s=relay / duration / 2**30,
        relay_percent=100 * relay / total,
        small_p95_us=latency(0, 0.95),
        small_p99_us=latency(0, 0.99),
        large_p95_us=latency(1, 0.95),
        interrupted=raw["interrupted"],
        q5_busy_fraction=sum(point["inflight"][large_nic] > 0 for point in trace)
        / len(trace),
        q4_busy_fraction=sum(point["inflight"][small_nic] > 0 for point in trace)
        / len(trace),
    )


def choose(candidate, baseline, low, criteria):
    improvement = candidate["gib_s"] / baseline["gib_s"] - 1
    slowdown = baseline["replays_per_second"] / candidate["replays_per_second"] - 1
    load_gate = (
        baseline["q5_busy_fraction"] >= criteria["busy_gate"]
        and baseline["large_p95_us"] >= criteria["latency_gate"] * low["large_p95_us"]
    )
    safe = slowdown <= criteria["slowdown_budget"] and not candidate["interrupted"]
    return (
        load_gate
        and safe
        and improvement >= criteria["min_gain"]
        and candidate["small_p99_us"]
        <= (1 + criteria["small_p99_budget"]) * baseline["small_p99_us"]
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path)
    cli.add_argument("progress_log", type=Path)
    cli.add_argument("--seed", type=int, default=27183)
    cli.add_argument("--guard", type=float, default=0.02)
    protocol = cli.add_mutually_exclusive_group()
    protocol.add_argument("--observe-only", action="store_true")
    protocol.add_argument("--low-dose", action="store_true")
    protocol.add_argument("--prime-control", action="store_true")
    args = cli.parse_args()
    if not 0 <= args.guard < 1:
        cli.error("guard must be a slowdown fraction between 0 and 1")
    criteria = dict(
        min_gain=0.03,
        slowdown_budget=args.guard,
        small_p99_budget=0.10,
        busy_gate=0.65,
        latency_gate=1.20,
    )
    path = args.directory.resolve()
    randomizer = random.Random(args.seed)
    progress = Progress(args.progress_log)
    baseline_history = {"burst": [], "paced": []}

    def run(phase, profile, fraction, pair):
        history = baseline_history[profile]
        reference = statistics.median(history[-3:]) if history else None
        result = summarize(
            path,
            phase,
            profile,
            fraction,
            args.seed,
            pair,
            progress,
            reference,
            args.guard,
            devices,
        )
        if fraction == 0 and phase != "control-primed":
            history.append(result["replays_per_second"])
        return result

    try:
        if args.observe_only:
            observe_without_reader(path, progress)
            return
        config = json.loads(Path(os.environ["MC_TENT_CONF"]).read_text())
        names = {rule["name"]: rule["devices"][0] for rule in config["policy"]}
        devices = names["direct4"], names["direct5"]
        if names["relay5"] != devices[1] or devices[0] == devices[1]:
            raise ValueError(
                "use two distinct NICs and match the first hop for large reads"
            )
        if args.prime_control:
            with (path / "control.json").open("x") as stream:
                print(
                    json.dumps(
                        dict(
                            seed=args.seed,
                            slowdown_budget=args.guard,
                            phases=["control-direct", "control-primed", "recovery"],
                        )
                    ),
                    file=stream,
                )
            run("control-direct", "burst", 0, 0)
            run("control-primed", "burst", 0, 0)
            run("recovery", "burst", 0, 1)
            return
        low = run("calibration", "paced", 0, 0)
        baseline = run("calibration", "burst", 0, 1)
        passes = []
        probes = [2, 5, 10] if args.low_dose else [25, 50]
        for fraction in probes:
            trial = run("calibration", "burst", fraction, 1)
            if choose(trial, baseline, low, criteria):
                passes.append(trial)
            if trial["interrupted"]:
                break
        low_trial = None if args.low_dose else run("calibration", "paced", 25, 0)
        selected = (
            max(passes, key=lambda row: row["gib_s"])["fraction"] if passes else 0
        )
        decision = dict(
            seed=args.seed,
            fraction=selected,
            probes=probes,
            paced_probe=low_trial["id"] if low_trial else None,
            **criteria,
        )
        (path / "frozen.json").write_text(json.dumps(decision, indent=2) + "\n")
        print("FROZEN", json.dumps(decision), flush=True)
        if args.low_dose and not selected:
            run("recovery", "burst", 0, 2)
            return
        for pair in range(3):
            profiles = (
                ["paced", "burst"] if pair == 0 and not args.low_dose else ["burst"]
            )
            randomizer.shuffle(profiles)
            for profile in profiles:
                rates = [0, selected if profile == "burst" else 0]
                order = [0, 1]
                if pair % 2 == 1:
                    order.reverse()
                for arm in order:
                    result = run(
                        "holdout-" + ("policy" if arm else "direct"),
                        profile,
                        rates[arm],
                        pair,
                    )
                    if arm and result["interrupted"]:
                        selected = 0
    finally:
        progress.done.set()
        progress.thread.join(timeout=1)
        progress.stream.close()


if __name__ == "__main__":
    main()
