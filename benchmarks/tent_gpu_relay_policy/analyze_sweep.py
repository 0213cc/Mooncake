import argparse
import gzip
import json
import statistics
from pathlib import Path

from burst_sweep import SHARES
from controller import measurement_row


def load_runs(path, devices):
    protocol = json.loads((path / "sweep.json").read_text())
    if protocol != dict(shares=list(SHARES), progress_windows=2, slowdown_guard=None):
        raise ValueError("unexpected sweep protocol")
    archive = path / "measurements.jsonl.gz"
    if archive.exists():
        with gzip.open(archive, "rt") as stream:
            runs = list(map(json.loads, stream))
    else:
        runs = [
            json.loads(file.read_text()) for file in path.glob("sweep-*-burst-*.json")
        ]
    runs.sort(key=lambda run: run["pair"])
    counters = [
        json.loads(line) for line in (path / "nvlink.jsonl").read_text().splitlines()
    ]
    if len(runs) != len(SHARES) or len(counters) != len(runs):
        raise ValueError("incomplete sweep")
    rows = []
    for index, (run, counter, share) in enumerate(zip(runs, counters, SHARES)):
        data = run["measurement"]
        samples = run["progress"]
        if (
            run["pair"],
            run["phase"],
            run["profile"],
            run["fraction"],
            run["reference"],
            run["interrupted"],
        ) != (index, "sweep", "burst", share, None, False) or (
            data["profile"],
            data["fraction"],
            counter["id"],
        ) != ("burst", share, run["id"]):
            raise ValueError(f"arm metadata mismatch at {index}")
        windows = [
            (end[0] - start[0], end[1] - start[1])
            for start, end in zip(samples, samples[1:])
        ]
        if len(windows) != 2 or any(
            not 25 < seconds < 38 or count <= 0 for seconds, count in windows
        ):
            raise ValueError(f"invalid foreground progress at {index}")
        if not (samples[-1][0] - samples[0][0] <= data["seconds"] < 103) or (
            rows and samples[0][0] <= rows[-1]["end"]
        ):
            raise ValueError(
                f"progress outside the reader's traffic interval at {index}"
            )
        row = measurement_row(run, *devices)
        rows.append(
            dict(
                share=share,
                index=index,
                midpoint=(samples[0][0] + samples[-1][0]) / 2,
                end=samples[-1][0],
                windows=windows,
                ms=1000 / row["replays_per_second"],
                goodput=row["gib_s"],
                assigned=row["relay_gib_s"],
                nvlink=counter["tx_kib"] / 2**20 / data["seconds"],
            )
        )
    return rows


def compare(rows):
    direct = [row for row in rows if not row["share"]]
    for row in rows:
        if not row["share"]:
            continue
        left = next(base for base in reversed(direct) if base["index"] < row["index"])
        right = next(base for base in direct if base["index"] > row["index"])
        weight = (row["midpoint"] - left["midpoint"]) / (
            right["midpoint"] - left["midpoint"]
        )
        direct_ms = left["ms"] + weight * (right["ms"] - left["ms"])
        direct_goodput = left["goodput"] + weight * (right["goodput"] - left["goodput"])
        yield dict(
            **row,
            direct_ms=direct_ms,
            delta_ms=row["ms"] - direct_ms,
            slowdown=row["ms"] / direct_ms - 1,
            gain=row["goodput"] / direct_goodput - 1,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--nics", nargs=2, default=["mlx5_4", "mlx5_5"])
    args = parser.parse_args()
    rows = load_runs(args.directory, args.nics)
    trials = list(compare(rows))
    direct = [row for row in rows if row["share"] == 0]
    print(
        f'Direct ({len(direct)} runs): {statistics.mean(row["ms"] for row in direct):.4f} ms/replay, '
        f'{statistics.mean(row["goodput"] for row in direct):.3f} GiB/s'
    )
    print(
        "arm share direct_ms replay_ms extra_ms slowdown_% GPU0_GiB/s gain_% assigned_GiB/s NVLink_Tx_GiB/s"
    )
    for row in trials:
        print(
            f'{row["index"]:2} {row["share"]:3} {row["direct_ms"]:.4f} {row["ms"]:.4f} '
            f'{row["delta_ms"]:+.4f} {100 * row["slowdown"]:+.3f} {row["goodput"]:.3f} '
            f'{100 * row["gain"]:+.3f} {row["assigned"]:.3f} {row["nvlink"]:.3f}'
        )
    print(
        "share mean_direct_ms mean_replay_ms mean_extra_ms mean_slowdown_% mean_GPU0_GiB/s mean_gain_%"
    )
    for share in sorted({row["share"] for row in trials}):
        group = [row for row in trials if row["share"] == share]
        means = [
            statistics.mean(row[field] for row in group)
            for field in ("direct_ms", "ms", "delta_ms", "slowdown", "goodput", "gain")
        ]
        direct_ms, replay_ms, extra_ms, slowdown, goodput, gain = means
        print(
            f"{share:3} {direct_ms:.4f} {replay_ms:.4f} {extra_ms:+.4f} {100 * slowdown:+.3f} {goodput:.3f} {100 * gain:+.3f}"
        )
    peak_arm = max(trials, key=lambda row: row["delta_ms"])
    print(
        f'peak arm {peak_arm["index"]} share {peak_arm["share"]}% extra {peak_arm["delta_ms"]:.4f} ms/replay'
    )
    extra_ms, index, share, count, elapsed, direct_seconds = max(
        (
            1000 * seconds / count - row["direct_ms"],
            row["index"],
            row["share"],
            count,
            seconds,
            count * row["direct_ms"] / 1000,
        )
        for row in trials
        for seconds, count in row["windows"]
    )
    print(
        f"peak window in arm {index} share {share}% extra {extra_ms:.4f} ms/replay, "
        f"{count} replays in {elapsed:.4f} s vs direct estimate {direct_seconds:.4f} s, "
        f"extra {elapsed - direct_seconds:.4f} s"
    )
    for row in trials:
        if row["share"] == peak_arm["share"]:
            count = sum(completed for _, completed in row["windows"])
            elapsed = sum(seconds for seconds, _ in row["windows"])
            direct_seconds = count * row["direct_ms"] / 1000
            print(
                f'arm {row["index"]} measured {count} replays in {elapsed:.4f} s, '
                f'direct estimate {direct_seconds:.4f} s, extra {elapsed - direct_seconds:.4f} s'
            )


if __name__ == "__main__":
    main()
