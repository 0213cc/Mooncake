"""Compare the two frozen relay shares within new, counterbalanced SGLang runs."""

import argparse
import csv
import json
import os
import shutil
from pathlib import Path
from statistics import mean

from bandwidth_open import (
    PAGE_BYTES,
    PLAN_SHA256,
    SIZES,
    TRACE,
    WINDOWS,
    archive,
    audit_warm,
    buckets,
    effect,
    frozen,
    gate,
    layout,
    load,
    metrics,
    read_run,
    records,
    require,
    run,
    serial,
    sha256,
    write,
)
from bandwidth_outputs import compare as compare_outputs, read_run as output_rows
from bandwidth_replay import balanced_order
from bandwidth_sensitivity import compare as compare_runs, run_values

# Frozen before observing any relay run of the open-loop experiment.
PROFILES = {
    "fixed": "8ebe968041ec7cde650b99f0a20341abd8ff23b41ac626a69a99648ab1b91c96",
    "relay": "b9f21359c15803fd1ee8b4b9efdadbf8d00a5a043ef9e35173aa07480fdafb76",
}
CALIBRATION = "74c0b4d2e1b9dbb27d53cfd4c9e34c115f775be9b524072ede077997d3f87510"


def order():
    codes = {"fixed": "f", "relay": "c"}
    return [
        {arm: codes[arm] + f"{i:02d}" for arm in pair}
        for i, pair in enumerate(
            (
                ("fixed", "relay"),
                ("relay", "fixed"),
                ("relay", "fixed"),
                ("fixed", "relay"),
                ("fixed", "relay"),
                ("relay", "fixed"),
            ),
            1,
        )
    ]


def verify(dest):
    actual = load(dest / "order.json")
    require(
        [list(b.items()) for b in actual] == [list(b.items()) for b in order()],
        "Changed paired schedule",
    )
    for name, digest in PROFILES.items():
        frozen(dest / f"{name}.json", digest)
    return actual


def prepare(dest, source, calibration):
    models = frozen(calibration, CALIBRATION)
    require(
        models["profile"] == frozen(source / "profile.json", PROFILES["relay"]),
        "Inconsistent transfer calibration",
    )
    prior = load(source / "summary.json")
    original = load(source / "order.json")
    names = [name for b in original for name in b.values()]
    require(
        [list(b.items()) for b in original]
        == [list(b.items()) for b in balanced_order()]
        and set(names) == set(prior["arms"])
        and "relay_vs_direct" in prior["deltas"],
        "Open-loop stage incomplete",
    )
    first = source / original[0]["direct"]
    probe = load(first / "probe.json")
    require(probe["depth"] == 1 and probe["arm"] == "direct", "Wrong reference")
    dest.mkdir()
    shutil.copytree(source / "snapshot", dest / "snapshot")
    shutil.copyfile(source / "profile.json", dest / "relay.json")
    write(dest / "fixed.json", models["models"]["constant"]["profile"])
    write(dest / "order.json", order())
    write(
        dest / "source.json",
        dict(
            previous_summary_sha256=sha256(source / "summary.json"),
            previous_end_ns=load(source / names[-1] / "window.json")["end_ns"],
            reference=load(first / "byte-0.json")["page_sha256"],
            binding_sha256=probe["binding_sha256"],
            depth=probe["depth"],
            calibration_sha256=CALIBRATION,
        ),
    )
    verify(dest)
    inputs(dest)


def inputs(dest):
    source = load(dest / "source.json")
    snap = dest / "snapshot"
    setup = load(snap / "setup.json")
    cases = load(snap / "prompts.json")
    clock = load(snap / "warm_window.json")
    require(
        source["calibration_sha256"] == CALIBRATION
        and source["depth"] == 1
        and setup["plan"] == PLAN_SHA256
        and setup["trace"] == TRACE
        and setup["windows"] == [list(x) for x in WINDOWS]
        and setup["remote_pages"] == sum(SIZES)
        and setup["page_bytes"] == PAGE_BYTES
        and setup["frozen_after_warm"]
        and setup["warm_mode"] == clock["warm_mode"] == "prefix"
        and [c["pages"] for c in cases] == list(SIZES)
        and [k for c in cases for k in c["keys"]] == list(range(sum(SIZES))),
        "Wrong source manifest or experimental setup",
    )
    warm = audit_warm(records(snap / "warm.jsonl.gz"), cases, clock)
    return source, cases, warm


def read(dest, arm, name, data, end):
    source, cases, warm = data
    path = dest / name
    probe = load(path / "probe.json")
    clock = load(path / "window.json")
    # Both arms exercise the same relay implementation. Measure the distinction
    # in the profile, which is checked against the config of both ranks.
    expected = 18 if arm == "fixed" else 21
    require(
        probe["binding_sha256"] == source["binding_sha256"]
        and probe["depth"] == source["depth"]
        and len(probe["probe_reads"]) == 2
        and all(set(row) == {expected} for row in probe["probe_reads"])
        and end < clock["start_ns"] < clock["end_ns"],
        "Wrong build, execution depth, relay admission or ordering",
    )
    rows, report = read_run(
        path, cases, warm, "relay", dest / f"{arm}.json", source["reference"]
    )
    return rows, report, clock["end_ns"]


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze(dest):
    schedule = verify(dest)
    data = inputs(dest)
    end = data[0]["previous_end_ns"]
    results = {}
    pooled = {arm: [] for arm in PROFILES}
    delta = {}
    outputs = []
    previous = {}
    for block in schedule:
        ledgers = {}
        signatures = {}
        for arm, name in block.items():
            rows, report, end = read(dest, arm, name, data, end)
            results[name] = report
            pooled[arm].extend(rows)
            ledgers[arm] = rows
            signatures[arm] = output_rows(dest / name, True)
            if arm in previous:
                old, control = previous[arm]
                outputs.append(
                    dict(
                        base=old, test=name, **compare_outputs(control, signatures[arm])
                    )
                )
            previous[arm] = name, signatures[arm]
        outputs.append(
            dict(
                base=block["fixed"],
                test=block["relay"],
                **compare_outputs(signatures["fixed"], signatures["relay"]),
            )
        )
        for x, y in zip(
            buckets(ledgers["fixed"]), buckets(ledgers["relay"]), strict=True
        ):
            require(
                x[0] == y[0]
                and [r["index"] for r in x[1]] == [r["index"] for r in y[1]],
                "Unpaired arrivals",
            )
            delta.setdefault(x[0], []).append(
                mean(
                    b["ttft_ms"] - a["ttft_ms"] for a, b in zip(x[1], y[1], strict=True)
                )
            )
    values = {name: run_values(result, True) for name, result in results.items()}
    sensitivity = list(compare_runs(schedule, values, "fixed", "relay"))
    summary = dict(
        arms=results,
        pooled={
            arm: {k: metrics(v) for k, v in buckets(rows)}
            for arm, rows in pooled.items()
        },
        deltas={"relay_vs_fixed": {k: effect(v) for k, v in delta.items()}},
    )
    return summary, outputs, sensitivity


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "phase",
        choices=(
            "prepare",
            "schedule",
            "before",
            "probe",
            "time",
            "after",
            "serial",
            "pack",
            "analyze",
        ),
    )
    cli.add_argument("dest", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--calibration", type=Path)
    cli.add_argument("--name")
    cli.add_argument("--arm", choices=PROFILES)
    cli.add_argument("--tables", action="store_true")
    opts = cli.parse_args()
    dest = opts.dest
    if opts.phase == "prepare":
        if not opts.source or not opts.calibration:
            cli.error("prepare requires --source and --calibration")
        prepare(dest, opts.source, opts.calibration)
        return
    if opts.phase == "schedule":
        for block in verify(dest):
            for arm, name in block.items():
                print(arm, name, PROFILES[arm])
        return
    if opts.phase == "analyze":
        summary, outputs, sensitivity = analyze(dest)
        if opts.tables:
            write_csv(dest / "outputs.csv", outputs)
            write_csv(dest / "sensitivity.csv", sensitivity)
        print(json.dumps(summary, separators=(",", ":"), allow_nan=False))
        return
    name, arm = opts.name, opts.arm
    root = Path(os.environ["RELAY_ROOT"])
    require(
        name
        and any(b.get(arm) == name for b in verify(dest))
        and Path(os.environ["RELAY_BANDWIDTH_PROFILE"]).resolve()
        == (dest / f"{arm}.json").resolve()
        and os.environ["RELAY_PROFILE_SHA256"] == PROFILES[arm]
        and sha256(root / "conversation_trace.jsonl") == TRACE,
        "Unregistered run, changed policy or wrong input trace",
    )
    folder = root / name
    plan = frozen(root / "plan.json", PLAN_SHA256)
    if opts.phase == "time":
        run(root, folder, plan, False)
    elif opts.phase == "serial":
        serial(folder, plan)
    elif opts.phase == "pack":
        archive(root, folder, dest / name)
        data = inputs(dest)
        _, report, _ = read(dest, arm, name, data, data[0]["previous_end_ns"])
        print(name, report["summary"]["all"]["ttft_ms"], report["donor_tx_over_remote"])
    else:
        gate(root, folder, "relay", opts.phase, layout)


if __name__ == "__main__":
    main()
