"""End-to-end single-input validation with matched lengths and byte rates."""

import argparse
import json
import os
from pathlib import Path

from bandwidth_batch import CONTROLS, EXPECTED, mode, profile
from bandwidth_lengths import LENGTHS, RATES, SHAPES
from bandwidth_long_reads import describe, read, subsets
from bandwidth_long_setup import freeze, inputs, prepare, remote, send, verify, warm
from bandwidth_open import (
    LAYERS,
    TRACE,
    archive,
    config_check,
    effect,
    frozen,
    gate,
    layout,
    load,
    require,
    serial,
    sha256,
    write,
)
from bandwidth_outputs import compare as compare_outputs
from bandwidth_sensitivity import compare as compare_runs
from bandwidth_share import PROFILES, write_csv
from bandwidth_spacing import pack as pack_prefill


def read_run(root, cases, arm, name, shape, digest, ref, previous_end):
    source = load(root / "source.json")
    folder = root / name
    probe = load(folder / "probe.json")
    choice = profile(arm)
    require(
        probe["profile_sha256"] == PROFILES[choice]
        and probe["depth"] == 1
        and probe["arm"] == mode(arm)
        and probe["binding_sha256"] == source["binding_sha256"]
        and probe["probe_reads"]
        == [[EXPECTED[arm]] * LAYERS if arm != "direct" else [] for _ in (0, 1)],
        "Unexpected 48-page probe, profile or depth",
    )
    for rank in (0, 1):
        cfg = load(folder / f"config-{rank}.json")
        config_check(
            cfg, rank, mode(arm), load(root / f"{choice}.json"), 1, "RUN/rails"
        )
        require(cfg["transports"]["nvlink"] == {"enable": True}, "Copy path changed")
    return read(folder, cases, shape, EXPECTED[arm], ref, digest, previous_end)


def score(s):
    ttft = s["ttft_ms"]
    return dict(
        mean_ms=ttft["mean"],
        p50_ms=ttft["p50"],
        p95_ms=ttft["p95"],
        p99_ms=ttft["p99"],
        scheduled_ms=s["scheduled_ttft_ms"]["mean"],
        queue_ms=s["queue_ms"]["mean"],
        e2e_ms=s["e2e_ms"]["mean"],
        outside_queue_ms=s["outside_queue_ms"],
        joint=s["joint"] / s["requests"],
    )


def deltas(blocks, runs, base, test):
    contrasts = {}
    for b in blocks:
        for k, v in runs[b[base]]["summary"].items():
            change = (
                runs[b[test]]["summary"][k]["ttft_ms"]["mean"] - v["ttft_ms"]["mean"]
            )
            contrasts.setdefault(k, []).append(change)
    for other in ("U", "H"):
        contrasts["L_minus_" + other] = [
            longer - shorter
            for longer, shorter in zip(contrasts["L"], contrasts[other], strict=True)
        ]
    return {k: effect(v) for k, v in contrasts.items()}


def analyze(root):
    source, blocks = verify(root)
    cases, end = inputs(root)
    ref = load(root / "reference.json")
    runs, pooled, outputs = {}, {k: [] for k in EXPECTED}, []
    for shape, b in zip(SHAPES, blocks, strict=True):
        signatures = {}
        for arm, name in b.items():
            rows, report, end = read_run(
                root, cases, arm, name, shape, source["plan"], ref, end
            )
            pooled[arm].extend(rows)
            runs[name] = report
            signatures[arm] = (rows, load(root / name / "serial.json"), None)
        for a, c in CONTROLS:
            outputs.append(
                dict(
                    base=b[a],
                    test=b[c],
                    **compare_outputs(signatures[a], signatures[c]),
                )
            )
    changes = {}
    sensitivity = []
    for base, test in CONTROLS:
        changes[test + "_vs_" + base] = deltas(blocks, runs, base, test)
        for cohort in ("all", *RATES):
            values = {n: score(v["summary"][cohort]) for n, v in runs.items()}
            sensitivity.extend(
                dict(cohort=cohort, **r)
                for r in compare_runs(blocks, values, base, test)
            )
    return (
        dict(
            arms=runs,
            pooled={
                a: {k: describe(v) for k, v in subsets(z)} for a, z in pooled.items()
            },
            deltas=changes,
        ),
        outputs,
        sensitivity,
    )


def phase(args):
    root = args.dest
    source, blocks = verify(root)
    if args.phase == "schedule":
        for b in blocks:
            for arm, name in b.items():
                print(arm, name, mode(arm), profile(arm), PROFILES[profile(arm)])
        return
    run = Path(os.environ["RELAY_ROOT"])
    require(
        os.environ["RELAY_EXPECTED_SHA256"] == source["binding_sha256"]
        and os.environ["TENT_REPLAY_BACKLOG_LIMIT"] == "80"
        and sha256(run / "conversation_trace.jsonl") == TRACE,
        "Wrong binding, backlog alarm or trace",
    )
    workload = frozen(run / "plan.json", source["plan"])
    setup = {"warm": warm, "remote": remote, "freeze": freeze}
    if args.phase in setup:
        setup[args.phase](run, root)
        return
    arm, name = args.arm, args.name
    (i,) = [i for i, b in enumerate(blocks) if b.get(arm) == name]
    path = run / name
    require(
        os.environ["RELAY_PROFILE_SHA256"] == PROFILES[profile(arm)]
        and Path(os.environ["RELAY_BANDWIDTH_PROFILE"]).resolve()
        == (root / f"{profile(arm)}.json").resolve(),
        "Wrong profile",
    )
    if args.phase == "time":
        send(root, path, SHAPES[i])
    elif args.phase == "serial":
        serial(path, workload)
    elif args.phase == "pack":
        archive(run, path, root / name)
        pack_prefill(path, root / name / "prefill.jsonl.gz", LENGTHS)
        ref = load(run / "reference.json")
        if not (root / "reference.json").exists():
            require(name == blocks[0]["direct"], "Need direct reference")
            write(root / "reference.json", ref)
        require(ref == load(root / "reference.json"), "Changed byte reference")
        cases, end = inputs(root)
        _, r, _ = read_run(root, cases, arm, name, SHAPES[i], source["plan"], ref, end)
        print(name, r["summary"]["L"]["ttft_ms"], r["donor_tx_over_remote"])
    else:
        gate(run, path, mode(arm), args.phase, layout)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "phase",
        choices=(
            "prepare",
            "warm",
            "remote",
            "freeze",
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
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--arm", choices=EXPECTED)
    cli.add_argument("--name")
    cli.add_argument("--tables", action="store_true")
    opts = cli.parse_args()
    if opts.phase == "prepare":
        if not opts.previous:
            cli.error("prepare requires --previous")
        prepare(Path(os.environ["RELAY_ROOT"]), opts.dest, opts.previous)
    elif opts.phase == "analyze":
        report, outputs, sensitivity = analyze(opts.dest)
        if opts.tables:
            write_csv(opts.dest / "outputs.csv", outputs)
            write_csv(opts.dest / "sensitivity.csv", sensitivity)
        print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    else:
        phase(opts)
