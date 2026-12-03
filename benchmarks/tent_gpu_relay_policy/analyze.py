import argparse
import gzip
import json
import math
from pathlib import Path

from controller import choose, measurement_row


def change(after, before):
    return 100 * (after / before - 1)


def comparisons(rows):
    for trial in rows:
        if trial["phase"] == "calibration" and trial["fraction"]:
            baseline_phase = "calibration"
        elif trial["phase"] == "holdout-policy":
            baseline_phase = "holdout-direct"
        elif trial["phase"] == "control-primed":
            baseline_phase = "control-direct"
        else:
            continue
        baseline = next(
            (
                row
                for row in rows
                if row["phase"] == baseline_phase
                and row["profile"] == trial["profile"]
                and row["pair"] == trial["pair"]
                and row["fraction"] == 0
            ),
            None,
        )
        if baseline is None:
            raise ValueError(f'missing paired direct run for {trial["id"]}')
        yield trial, baseline


def main():
    cli = argparse.ArgumentParser(
        description="Recompute the paired results from the archived reader traces."
    )
    cli.add_argument("results", type=Path)
    cli.add_argument(
        "--nics", nargs=2, default=["mlx5_4", "mlx5_5"], metavar=("SMALL", "LARGE")
    )
    args = cli.parse_args()
    results = args.results
    control_path = results / "control.json"
    protocol = json.loads(
        (control_path if control_path.exists() else results / "frozen.json").read_text()
    )
    recorded = [
        json.loads(line)
        for line in (results / "sessions.jsonl").read_text().splitlines()
    ]
    archive = results / "measurements.jsonl.gz"
    if archive.exists():
        with gzip.open(archive, "rt") as stream:
            runs = {item["id"]: item for item in map(json.loads, stream)}
    else:
        runs = {
            item["id"]: json.loads((results / (item["id"] + ".json")).read_text())
            for item in recorded
        }
    if set(runs) != {item["id"] for item in recorded} or len(runs) != len(recorded):
        raise ValueError("session list and raw measurements differ")
    rows = []
    for original in recorded:
        raw = runs[original["id"]]
        row = measurement_row(raw, *args.nics)
        for key, value in original.items():
            if isinstance(value, float) and math.isclose(
                value, row[key], rel_tol=1e-10
            ):
                continue
            if row[key] != value:
                raise ValueError(f'{row["id"]}: mismatch for {key}')
        progress = raw["progress"]
        speeds = [
            (end[1] - begin[1]) / (end[0] - begin[0])
            for begin, end in zip(progress, progress[1:])
        ]
        tripped = bool(
            (row["fraction"] or row["phase"] == "control-primed")
            and raw["reference"]
            and any(
                raw["reference"] / speed - 1 > protocol["slowdown_budget"]
                for speed in speeds
            )
        )
        if tripped != raw["interrupted"]:
            raise ValueError(f'{row["id"]}: guard decision mismatch')
        rows.append(row)
    low = next(
        (
            row
            for row in rows
            if row["phase"] == "calibration"
            and row["profile"] == "paced"
            and not row["fraction"]
        ),
        None,
    )
    accepted = []
    print(
        "phase profile pair eligible_% assigned_bytes_% goodput_change_% GPU1_time_change_% small_P99_change_%"
    )
    for trial, direct in comparisons(rows):
        print(
            f'{trial["phase"]} {trial["profile"]} {trial["pair"]} {trial["fraction"]} {trial["relay_percent"]:.3f} '
            f'{change(trial["gib_s"], direct["gib_s"]):+.3f} '
            f'{change(direct["replays_per_second"], trial["replays_per_second"]):+.3f} '
            f'{change(trial["small_p99_us"], direct["small_p99_us"]):+.3f}'
        )
        if (
            trial["phase"] == "calibration"
            and trial["profile"] == "burst"
            and choose(trial, direct, low, protocol)
        ):
            accepted.append(trial)
    if control_path.exists():
        if [row["phase"] for row in rows] != protocol["phases"] or any(
            row["relay_percent"] for row in rows
        ):
            raise ValueError(
                "priming control requires direct, primed, recovery and zero timed relay bytes"
            )
        print(
            f"{len(rows)} verified runs; primed arm issued two relay warm-ups and zero timed relay requests"
        )
        return
    selected = (
        max(accepted, key=lambda row: row["gib_s"])["fraction"] if accepted else 0
    )
    if selected != protocol["fraction"]:
        raise ValueError("frozen decision mismatch")
    print(f"{len(rows)} verified runs; frozen share of eligible requests = {selected}%")
    observation = results / "post-traffic.json"
    if observation.exists():
        samples = json.loads(observation.read_text())["progress"]
        speeds = [
            (end[1] - begin[1]) / (end[0] - begin[0])
            for begin, end in zip(samples, samples[1:])
        ]
        print(
            "GPU1 replays/s after stopping benchmark traffic:",
            ", ".join(f"{speed:.3f}" for speed in speeds),
        )


if __name__ == "__main__":
    main()
