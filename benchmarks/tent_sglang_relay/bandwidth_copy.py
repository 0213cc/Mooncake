"""SGLang follow-up after a gated transport change, plus equal-rate HTTP arrivals."""

import argparse
import asyncio
import json
import os
import shutil
from pathlib import Path

from bandwidth_arrivals import SHAPES, describe, jobs, read_arrivals, subsets
from bandwidth_open import (
    LAYERS,
    PLAN_SHA256,
    TRACE,
    archive,
    buckets,
    effect,
    frozen,
    gate,
    layout,
    load,
    metrics,
    read_run,
    replay,
    require,
    run,
    schedule,
    serial,
    sha256,
    write,
)
from bandwidth_outputs import compare as compare_outputs
from bandwidth_ranges import MARKER, order as range_order
from bandwidth_sensitivity import compare as compare_runs, run_values
from bandwidth_share import PROFILES, inputs, write_csv

PULSE = "copy"
SPACING = "spacing"


def order(study, ready):
    if study == PULSE:
        require(ready, "Candidate did not pass the real-range gate")
        code = {"direct": "n", "relay": "v", "ready": "x"}
        return [
            {arm: f"{code[arm]}{i:02d}" for arm in b}
            for i, b in enumerate(range_order(), 1)
        ]
    require(study == SPACING, "Expected a time-based experiment")
    names = {"d": "direct", "x": "ready" if ready else "relay"}
    return [
        {names[c]: f"{c}p{i:02d}" for c in group}
        for i, group in enumerate(("dx", "xd", "xd", "dx", "dx", "xd"), 1)
    ]


def prepare(dest, share, ranges, study, previous):
    provenance, _, _ = inputs(share)
    result = load(ranges / "summary.json")
    ranged = load(ranges / "source.json")
    ready = result["proceed"]
    blocks = order(study, ready)
    names = [name for b in range_order() for name in b.values()]
    require(
        set(result["arms"]) == set(names)
        and ranged["previous_summary_sha256"] == sha256(share / "summary.json")
        and ranged["donor_binding"] == provenance["binding_sha256"]
        and sha256(share / "relay.json") == PROFILES["relay"],
        "Mismatched range experiment",
    )
    previous_end = result["arms"][names[-1]]["end"]
    if study == SPACING and ready:
        require(previous is not None, "Complete pulse experiment first")
        prior = load(previous / "summary.json")
        completed = [v for b in order(PULSE, True) for v in b.values()]
        require(
            set(prior["arms"]) == set(completed)
            and load(previous / "source.json")["previous_summary_sha256"]
            == sha256(ranges / "summary.json"),
            "Incomplete or different pulse experiment",
        )
        previous_end = load(previous / completed[-1] / "window.json")["end_ns"]
    else:
        previous = ranges
    dest.mkdir()
    shutil.copytree(share / "snapshot", dest / "snapshot")
    shutil.copyfile(share / "relay.json", dest / "profile.json")
    write(dest / "order.json", blocks)
    write(
        dest / "source.json",
        dict(
            provenance,
            study=study,
            ready=ready,
            previous_end_ns=previous_end,
            previous_summary_sha256=sha256(previous / "summary.json"),
            range_summary_sha256=sha256(ranges / "summary.json"),
            donor_binding=ranged["donor_binding"],
            binding_sha256=ranged["binding"] if ready else ranged["donor_binding"],
            spacing=list(SHAPES) if study == SPACING else None,
        ),
    )
    verify(dest)


def verify(dest):
    source = load(dest / "source.json")
    blocks = load(dest / "order.json")
    study = source["study"]
    require(
        [list(b.items()) for b in blocks]
        == [list(b.items()) for b in order(study, source["ready"])]
        and source["spacing"] == (list(SHAPES) if study == SPACING else None)
        and (source["binding_sha256"] != source["donor_binding"]) == source["ready"]
        and sha256(dest / "profile.json") == PROFILES["relay"],
        "Unexpected order, mode, binding or profile",
    )
    return source, blocks


def mode(arm):
    return "direct" if arm == "direct" else "relay"


def validate_copy(folder, source, arm):
    expected = 21 * LAYERS if arm == "ready" else 0
    probe = load(folder / "probe.json")
    require(
        probe["arm"] == mode(arm)
        and probe["binding_sha256"] == source["binding_sha256"]
        and probe["profile_sha256"] == PROFILES["relay"]
        and probe["depth"] == 1
        and probe["probe_reads"]
        == (
            [[] for _ in (0, 1)] if arm == "direct" else [[21] * LAYERS for _ in (0, 1)]
        )
        and load(folder / "copies.json") == [expected, expected],
        "Wrong relay probe, copy count or binding",
    )
    for rank in (0, 1):
        current = load(folder / f"config-{rank}.json")["transports"]["nvlink"]
        cfg = {"enable": True}
        if source["ready"]:
            cfg["relay_rdma_ready"] = arm == "ready"
        require(current == cfg, "Copy path changed")


def read(dest, data, arm, name, i, end):
    source, cases, warm = data
    path = dest / name
    validate_copy(path, source, arm)
    clock = load(path / "window.json")
    require(end < clock["start_ns"] < clock["end_ns"], "Overlapping restarts")
    if source["study"] == PULSE:
        rows, report = read_run(
            path, cases, warm, mode(arm), dest / "profile.json", source["reference"]
        )
    else:
        from bandwidth_replay import config_check

        for rank in (0, 1):
            config_check(
                load(path / f"config-{rank}.json"),
                rank,
                mode(arm),
                load(dest / "profile.json"),
                1,
                "RUN/rails",
            )
        rows, report = read_arrivals(
            path, cases, warm, arm != "direct", source["reference"], SHAPES[i]
        )
    return rows, report, clock["end_ns"]


def effects(blocks, runs, base, test, spacing):
    values = {}
    for block in blocks:
        for key, cell in runs[block[base]]["summary"].items():
            change = (
                runs[block[test]]["summary"][key]["ttft_ms"]["mean"]
                - cell["ttft_ms"]["mean"]
            )
            values.setdefault(key, []).append(change)
    if spacing:
        values["interaction"] = [
            p - u for p, u in zip(values["P"], values["U"], strict=True)
        ]
    return {k: effect(v) for k, v in values.items()}


def analyze(dest):
    source, blocks = verify(dest)
    data = inputs(dest)
    spacing = source["study"] == SPACING
    pairs = [("direct", "ready" if source["ready"] else "relay")]
    if not spacing:
        pairs.extend([("direct", "relay"), ("relay", "ready")])
    end = source["previous_end_ns"]
    runs, pooled, previous = {}, {arm: [] for arm in blocks[0]}, {}
    outputs = []

    def contrast(name, other, sigs):
        return dict(base=name, test=other, **compare_outputs(sigs[name], sigs[other]))

    for i, block in enumerate(blocks):
        signatures = {}
        for arm, name in block.items():
            rows, report, end = read(dest, data, arm, name, i, end)
            runs[name] = report
            pooled[arm].extend(rows)
            signatures[name] = (rows, load(dest / name / "serial.json"), None)
            tag = (arm, SHAPES[i] if spacing else None)
            if tag in previous:
                old, control = previous[tag]
                signatures[old] = control
                outputs.append(contrast(old, name, signatures))
            previous[tag] = (name, signatures[name])
        for base, test in pairs:
            outputs.append(contrast(block[base], block[test], signatures))
    group, score = (subsets, describe) if spacing else (buckets, metrics)
    deltas = {
        f"{test}_vs_{base}": effects(blocks, runs, base, test, spacing)
        for base, test in pairs
    }
    sensitivity = []
    for base, test in pairs:
        if spacing:
            for label in ("all", "P", "U"):
                values = {}
                for name, report in runs.items():
                    y = report["summary"][label]
                    values[name] = dict(
                        mean_ms=y["ttft_ms"]["mean"],
                        p50_ms=y["ttft_ms"]["p50"],
                        p95_ms=y["ttft_ms"]["p95"],
                        p99_ms=y["ttft_ms"]["p99"],
                        scheduled_ms=y["scheduled_ttft_ms"]["mean"],
                        queue_ms=y["queue_ms"]["mean"],
                        e2e_ms=y["e2e_ms"]["mean"],
                        outside_queue_ms=y["outside_queue_ms"],
                        store_ms=y["store_ms"]["mean"],
                        joint=y["joint"] / y["requests"],
                    )
                sensitivity.extend(
                    dict(cohort=label, **r)
                    for r in compare_runs(blocks, values, base, test)
                )
        else:
            values = {k: run_values(report, True) for k, report in runs.items()}
            sensitivity.extend(compare_runs(blocks, values, base, test))
    return (
        dict(
            arms=runs,
            pooled={
                arm: {key: score(data) for key, data in group(rows)}
                for arm, rows in pooled.items()
            },
            deltas=deltas,
        ),
        outputs,
        sensitivity,
    )


def donor_layout(root, host, storage, model):
    key = "RELAY_EXPECTED_SHA256"
    receiver = os.environ[key]
    try:
        os.environ[key] = os.environ["DONOR_SHA256"]
        layout(root, host, storage, model)
    finally:
        os.environ[key] = receiver


def phase(opts):
    dest = opts.dest
    source, blocks = verify(dest)
    if opts.phase == "schedule":
        for b in blocks:
            for arm, name in b.items():
                print(arm, name, mode(arm), int(not source["ready"]))
        return
    (i,) = [i for i, b in enumerate(blocks) if b.get(opts.arm) == opts.name]
    root = Path(os.environ["RELAY_ROOT"])
    name, arm = opts.name, opts.arm
    folder = root / name
    require(
        os.environ["DONOR_SHA256"] == source["donor_binding"]
        and os.environ["RELAY_EXPECTED_SHA256"] == source["binding_sha256"]
        and os.environ["RELAY_PROFILE_SHA256"] == PROFILES["relay"]
        and Path(os.environ["RELAY_BANDWIDTH_PROFILE"]).resolve()
        == (dest / "profile.json").resolve()
        and os.environ["COPY_MODE"] == arm
        and sha256(root / "conversation_trace.jsonl") == TRACE
        and load(root / "reference.json") == source["reference"],
        "Unexpected binaries, input or reference",
    )
    plan = frozen(root / "plan.json", PLAN_SHA256)
    if opts.phase == "time":
        if source["study"] == PULSE:
            run(root, folder, plan, False)
        else:
            schedule_items = list(jobs(schedule(plan), SHAPES[i]))
            with (folder / "requests.jsonl").open("x", buffering=1) as stream:
                clock = asyncio.run(
                    replay(int(os.environ["PORT_B"]), schedule_items, stream)
                )
            write(
                folder / "window.json", dict(clock, spacing=SHAPES[i], plan=PLAN_SHA256)
            )
    elif opts.phase == "serial":
        serial(folder, plan)
    elif opts.phase == "pack":
        archive(root, folder, dest / name)
        shutil.copyfile(folder / "copies.json", dest / name / "copies.json")
        _, report, _ = read(dest, inputs(dest), arm, name, i, source["previous_end_ns"])
        print(name, report["summary"]["all"]["ttft_ms"], report["donor_tx_over_remote"])
    else:
        gate(root, folder, mode(arm), opts.phase, donor_layout)
        if opts.phase == "probe":
            count = []
            for rank in (0, 1):
                with (folder / f"byte-{rank}.log").open(errors="replace") as f:
                    count.append(sum(MARKER in line for line in f))
                cfg = load(folder / f"B-{rank}.json")["transports"]["nvlink"]
                require(
                    cfg.get("relay_rdma_ready", False) == (arm == "ready"),
                    "Wrong copy mode",
                )
            require(
                count == [21 * LAYERS if arm == "ready" else 0] * 2,
                "Incorrect ready-copy probe",
            )
            write(folder / "copies.json", count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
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
    parser.add_argument("dest", type=Path)
    parser.add_argument("--study", choices=(PULSE, SPACING))
    parser.add_argument("--share", type=Path)
    parser.add_argument("--ranges", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--arm", choices=("direct", "relay", "ready"))
    parser.add_argument("--tables", action="store_true")
    opts = parser.parse_args()
    if opts.phase == "prepare":
        if not all([opts.study, opts.share, opts.ranges]):
            parser.error("prepare requires the study, share stage and range stage")
        prepare(opts.dest, opts.share, opts.ranges, opts.study, opts.previous)
    elif opts.phase == "analyze":
        report, outputs, sensitivity = analyze(opts.dest)
        if opts.tables:
            write_csv(opts.dest / "outputs.csv", outputs)
            write_csv(opts.dest / "sensitivity.csv", sensitivity)
        print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    else:
        phase(opts)


if __name__ == "__main__":
    main()
