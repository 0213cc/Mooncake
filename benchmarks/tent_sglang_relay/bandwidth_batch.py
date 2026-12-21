"""Compare native two-input calls with two independent calls at the same rate."""

import argparse
import asyncio
import json
import os
import shutil
from pathlib import Path

from analyze import distribution
from bandwidth_arrivals import BATCH_SHAPES, SHAPES, describe, read_arrivals
from bandwidth_copy import SPACING, order as spacing_order
from bandwidth_http import check_http, replay
from bandwidth_open import (
    LAYERS,
    PLAN_SHA256,
    TRACE,
    archive,
    config_check,
    effect,
    frozen,
    gate,
    layout,
    lines,
    load,
    require,
    serial,
    sha256,
    write,
)
from bandwidth_outputs import compare as compare_outputs
from bandwidth_pairing import by_spacing, first_token
from bandwidth_sensitivity import compare as compare_runs
from bandwidth_share import PROFILES, inputs, write_csv
from bandwidth_spacing import pack as pack_prefill

CONTROLS = (("direct", "relay"), ("direct", "fixed"), ("fixed", "relay"))
EXPECTED = dict(direct=0, fixed=18, relay=21)


def order():
    names = dict(d="direct", c="relay", f="fixed")
    return [
        {names[a]: f"{a}b{i:02d}" for a in b}
        for i, b in enumerate(("dcf", "cfd", "fdc", "cdf", "dfc", "fcd"), 1)
    ]


def profile(arm):
    return "fixed" if arm == "fixed" else "relay"


def mode(arm):
    return "direct" if arm == "direct" else "relay"


def verify(root):
    source, _, _ = inputs(root)
    rotation = load(root / "order.json")
    require(
        source["study"] == "batch"
        and source["spacing"] == list(BATCH_SHAPES)
        and not source["ready"]
        and source["binding_sha256"] == source["donor_binding"]
        and [list(b.items()) for b in rotation] == [list(b.items()) for b in order()]
        and all(
            sha256(root / f"{arm}.json") == digest for arm, digest in PROFILES.items()
        ),
        "Unexpected build, schedule or calibration",
    )
    return source, rotation


def prepare(root, previous, share):
    source, cases, _ = inputs(previous)
    blocks = load(previous / "order.json")
    prior = load(previous / "summary.json")
    ids = [run for b in blocks for run in b.values()]
    require(
        source["study"] == SPACING
        and not source["ready"]
        and source["spacing"] == list(SHAPES)
        and [list(b.items()) for b in blocks]
        == [list(b.items()) for b in spacing_order(SPACING, False)]
        and set(ids) == set(prior["arms"])
        and len(prior["deltas"]["relay_vs_direct"]["P"]["deltas_ms"]) == 6
        and source["binding_sha256"] == inputs(share)[0]["binding_sha256"]
        and cases == load(share / "snapshot/prompts.json")
        and sha256(previous / "profile.json") == PROFILES["relay"]
        and all(
            sha256(share / f"{a}.json") == digest for a, digest in PROFILES.items()
        ),
        "Expected a complete preceding study with the same snapshot",
    )
    root.mkdir()
    shutil.copytree(previous / "snapshot", root / "snapshot")
    for arm in PROFILES:
        shutil.copyfile(share / f"{arm}.json", root / f"{arm}.json")
    write(root / "order.json", order())
    write(
        root / "source.json",
        dict(
            source,
            study="batch",
            spacing=BATCH_SHAPES,
            previous_summary_sha256=sha256(previous / "summary.json"),
            previous_end_ns=load(previous / ids[-1] / "window.json")["end_ns"],
        ),
    )
    verify(root)


def groups(rows):
    yield "all", rows
    for label in ("B", "P"):
        selected = [x for x in rows if x["spacing"] == label]
        yield label, selected
        for volume in (90, 108):
            yield (
                f"{label}{volume}",
                [r for r in selected if r["planned_pages"] == volume],
            )


def details(rows):
    last = []
    for x, y in zip(rows[::2], rows[1::2], strict=True):
        require(
            x["index"] % 2 == 0
            and x["index"] + 1 == y["index"]
            and x["offset_ns"] == y["offset_ns"]
            and x["spacing"] == y["spacing"],
            "Lost an input pair",
        )
        last.append(
            (max(first_token(x), first_token(y)) - min(x["send_ns"], y["send_ns"]))
            / 1e6
        )
    return dict(**describe(rows), pair_last_token_ms=distribution(last))


def read(root, data, arm, name, shape, previous_end):
    source, cases, warm = data
    path = root / name
    probe = load(path / "probe.json")
    clock = load(path / "window.json")
    policy = profile(arm)
    require(
        probe["arm"] == mode(arm)
        and probe["binding_sha256"] == source["binding_sha256"]
        and probe["profile_sha256"] == PROFILES[policy]
        and probe["depth"] == 1
        and probe["probe_reads"]
        == [[EXPECTED[arm]] * LAYERS if arm != "direct" else [] for _ in (0, 1)]
        and previous_end < clock["start_ns"] < clock["end_ns"]
        and clock["guard"]["limit"] == 80,
        "Wrong policy, route, probe or order",
    )
    for rank in (0, 1):
        cfg = load(path / f"config-{rank}.json")
        config_check(
            cfg, rank, mode(arm), load(root / f"{policy}.json"), 1, "RUN/rails"
        )
        require(
            cfg["transports"]["nvlink"] == {"enable": True}, "Copy settings changed"
        )
    rows, report = read_arrivals(
        path,
        cases,
        warm,
        arm != "direct",
        source["reference"],
        shape,
        fixed=arm == "fixed",
    )
    check_http(rows, clock)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        n = a["pages"] + b["pages"]
        require(n in (90, 108), "Unexpected pair volume")
        a["planned_pages"] = b["planned_pages"] = n
    speed = by_spacing(path, rows, cases)
    report["summary"] = {k: details(v) for k, v in groups(rows)}
    for k, values in speed.items():
        require(
            values["remote_bytes"] == report["summary"][k]["remote_bytes"],
            "Rate denominator mismatch",
        )
    report["active"] = speed
    return rows, report, clock["end_ns"]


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
        store_ms=s["store_ms"]["mean"],
        joint=s["joint"] / s["requests"],
        pair_last_token_ms=s["pair_last_token_ms"]["mean"],
    )


def deltas(order, runs, base, test):
    by_label = {}
    for block in order:
        for key, s in runs[block[base]]["summary"].items():
            t = runs[block[test]]["summary"][key]
            by_label.setdefault(key, []).append(
                t["ttft_ms"]["mean"] - s["ttft_ms"]["mean"]
            )
    by_label["interaction"] = [
        x - y for x, y in zip(by_label["B"], by_label["P"], strict=True)
    ]
    return {k: effect(values) for k, values in by_label.items()}


def analyze(root):
    source, blocks = verify(root)
    data = inputs(root)
    runs, pooled, previous = {}, {a: [] for a in EXPECTED}, {}
    outputs = []
    end = source["previous_end_ns"]
    for block, shape in zip(blocks, BATCH_SHAPES, strict=True):
        signatures = {}

        def contrast(a, b):
            return dict(base=a, test=b, **compare_outputs(signatures[a], signatures[b]))

        for arm, name in block.items():
            rows, report, end = read(root, data, arm, name, shape, end)
            runs[name] = report
            pooled[arm].extend(rows)
            signatures[name] = (rows, load(root / name / "serial.json"), None)
            if (arm, shape) in previous:
                ref, values = previous[arm, shape]
                signatures[ref] = values
                outputs.append(contrast(ref, name))
            previous[arm, shape] = name, signatures[name]
        for a, b in CONTROLS:
            outputs.append(contrast(block[a], block[b]))
    changes = {}
    sensitivity = []
    for a, b in CONTROLS:
        changes[b + "_vs_" + a] = deltas(blocks, runs, a, b)
        for cohort in ("all", "B", "P"):
            values = {
                name: score(info["summary"][cohort]) for name, info in runs.items()
            }
            sensitivity.extend(
                dict(cohort=cohort, **r) for r in compare_runs(blocks, values, a, b)
            )
    result = dict(
        arms=runs,
        pooled={
            arm: {k: details(v) for k, v in groups(rows)}
            for arm, rows in pooled.items()
        },
        deltas=changes,
    )
    return result, outputs, sensitivity


def phase(opts):
    dest = opts.dest
    source, blocks = verify(dest)
    if opts.phase == "schedule":
        for block in blocks:
            for arm, name in block.items():
                print(arm, name, mode(arm), profile(arm), PROFILES[profile(arm)])
        return
    arm, name = opts.arm, opts.name
    (i,) = [i for i, b in enumerate(blocks) if b.get(arm) == name]
    root = Path(os.environ["RELAY_ROOT"])
    folder = root / name
    require(
        os.environ["RELAY_EXPECTED_SHA256"] == source["binding_sha256"]
        and os.environ["RELAY_PROFILE_SHA256"] == PROFILES[profile(arm)]
        and Path(os.environ["RELAY_BANDWIDTH_PROFILE"]).resolve()
        == (dest / f"{profile(arm)}.json").resolve()
        and os.environ["TENT_REPLAY_BACKLOG_LIMIT"] == "80"
        and sha256(root / "conversation_trace.jsonl") == TRACE
        and load(root / "reference.json") == source["reference"],
        "Wrong build, profile, workload, guard or reference",
    )
    plan = frozen(root / "plan.json", PLAN_SHA256)
    if opts.phase == "time":
        requests = folder / "requests.jsonl"
        shape = BATCH_SHAPES[i]
        with requests.open("x", buffering=1) as stream:
            window = asyncio.run(replay(int(os.environ["PORT_B"]), plan, shape, stream))
        write(
            folder / "window.json",
            dict(
                window,
                spacing=shape,
                plan=PLAN_SHA256,
                end_ns=max(r["end_ns"] for r in lines(requests)),
            ),
        )
    elif opts.phase == "serial":
        serial(folder, plan)
    elif opts.phase == "pack":
        archive(root, folder, dest / name)
        pack_prefill(folder, dest / name / "prefill.jsonl.gz")
        _, report, _ = read(
            dest, inputs(dest), arm, name, BATCH_SHAPES[i], source["previous_end_ns"]
        )
        print(name, report["summary"]["B"]["ttft_ms"], report["donor_tx_over_remote"])
    else:
        gate(root, folder, mode(arm), opts.phase, layout)


if __name__ == "__main__":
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
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--share", type=Path)
    cli.add_argument("--arm", choices=EXPECTED)
    cli.add_argument("--name")
    cli.add_argument("--tables", action="store_true")
    opt = cli.parse_args()
    if opt.phase == "prepare":
        if not opt.previous or not opt.share:
            cli.error("prepare requires --previous and --share")
        prepare(opt.dest, opt.previous, opt.share)
    elif opt.phase == "analyze":
        summary, outputs, sensitivity = analyze(opt.dest)
        if opt.tables:
            write_csv(opt.dest / "outputs.csv", outputs)
            write_csv(opt.dest / "sensitivity.csv", sensitivity)
        print(json.dumps(summary, separators=(",", ":"), allow_nan=False))
    else:
        phase(opt)
