"""Create a fresh 5,940-page snapshot for single long SGLang inputs."""

import asyncio
import os
import re
import shutil
import time
from pathlib import Path
from urllib.request import urlopen

from bandwidth_batch import order as batch_order, verify as verify_batch
from bandwidth_lengths import (
    LENGTHS,
    SHAPES,
    anonymize,
    audit,
    jobs,
    keys,
    plan,
)
from bandwidth_open import (
    NIC,
    PAGE_BYTES,
    TRACE,
    check_donor,
    compress,
    frozen,
    lines,
    load,
    records,
    replay,
    require,
    sha256,
    snapshot,
    verify_segments,
    write,
)
from bandwidth_share import CALIBRATION, PROFILES


def order():
    return [{a: n[0] + "l" + n[2:] for a, n in b.items()} for b in batch_order()]


def prepare(run, root, previous):
    old, blocks = verify_batch(previous)
    prior = load(previous / "summary.json")
    names = [n for b in blocks for n in b.values()]
    require(
        set(names) == set(prior["arms"])
        and len(prior["deltas"]["relay_vs_direct"]["B"]["deltas_ms"]) == 6,
        "Previous experiment incomplete",
    )
    require(
        not (run / "plan.json").exists() and not root.exists(),
        "Expected a new directory",
    )
    workload = plan(run / "conversation_trace.jsonl")
    root.mkdir()
    write(run / "plan.json", workload)
    for a in PROFILES:
        shutil.copyfile(previous / f"{a}.json", root / f"{a}.json")
    write(root / "order.json", order())
    write(
        root / "source.json",
        dict(
            study="long",
            trace=TRACE,
            shapes=SHAPES,
            plan=sha256(run / "plan.json"),
            binding_sha256=old["binding_sha256"],
            donor_binding=old["binding_sha256"],
            depth=1,
            calibration_sha256=CALIBRATION,
            previous_summary_sha256=sha256(previous / "summary.json"),
            previous_end_ns=load(previous / names[-1] / "window.json")["end_ns"],
        ),
    )
    verify(root)


def verify(root):
    source = load(root / "source.json")
    orders = load(root / "order.json")
    require(
        source["study"] == "long"
        and source["trace"] == TRACE
        and source["depth"] == 1
        and source["calibration_sha256"] == CALIBRATION
        and source["shapes"] == list(SHAPES)
        and source["binding_sha256"] == source["donor_binding"]
        and [list(b.items()) for b in orders] == [list(b.items()) for b in order()]
        and all(sha256(root / f"{a}.json") == d for a, d in PROFILES.items()),
        "Not the expected long-input study",
    )
    return source, orders


def inputs(root):
    source, _ = verify(root)
    folder = root / "snapshot"
    cases = load(folder / "prompts.json")
    setup = load(folder / "setup.json")
    require(
        setup
        == dict(
            remote_pages=sum(LENGTHS),
            page_bytes=PAGE_BYTES,
            trace=TRACE,
            plan=source["plan"],
            frozen_after_warm=True,
        )
        and cases == list(anonymize(cases))
        and len({x[k] for x in cases for k in ("input_sha", "half_sha")})
        == 2 * len(cases),
        "Incorrect prefix snapshot",
    )
    rows = audit(records(folder / "warm.jsonl.gz"), cases, "warm")
    window = load(folder / "warm_window.json")
    require(
        window["plan"] == source["plan"]
        and window["requests"] == len(rows)
        and window["end_ns"] == max(r["end_ns"] for r in rows)
        and source["previous_end_ns"]
        < window["start_ns"]
        <= min(r["send_ns"] for r in rows),
        "Invalid warmup",
    )
    return cases, window["end_ns"]


def send(root, folder, shape):
    source, _ = verify(root)
    workload = frozen(Path(os.environ["RELAY_ROOT"]) / "plan.json", source["plan"])
    items = list(jobs(workload["prompts"], shape))
    port = int(os.environ["PORT_A" if shape == "warm" else "PORT_B"])
    with (folder / "requests.jsonl").open("x", buffering=1) as f:
        timing = asyncio.run(replay(port, items, f))
    write(folder / "window.json", dict(timing, plan=source["plan"], spacing=shape))


def all_keys():
    with urlopen(os.environ["MASTER_ADMIN"] + "/get_all_keys", timeout=10) as response:
        return set(response.read().decode().splitlines())


def warm(run, root):
    host = os.environ["INFERENCE_IP"]
    verify_segments(host, os.environ["STORAGE_IP"], warm=True)
    check_donor(run, host)
    require(
        all(
            re.fullmatch(r"sglang_mooncake_store_warmup_key[0-9a-f]{32}", k)
            for k in all_keys()
        ),
        "Unexpected existing data",
    )
    send(root, run / "seed", "warm")


def expected(run, root):
    source, _ = verify(root)
    prompts = frozen(run / "plan.json", source["plan"])["prompts"]
    return keys(prompts, os.environ["MODEL_PATH"])


def check_placement(lookup, manifest, storage):
    require(
        len(set(lookup)) == sum(LENGTHS)
        and set(lookup) <= set(manifest)
        and all(
            manifest[k][0].rsplit(":", 1)[0] == storage and manifest[k][1] == PAGE_BYTES
            for k in lookup
        ),
        "Missing remote KV page or changed placement",
    )


def remote(run, root):
    from mooncake import _store

    host = os.environ["INFERENCE_IP"]
    storage = os.environ["STORAGE_IP"]
    verify_segments(host, storage, warm=True)
    lookup = expected(run, root)
    store = _store.MooncakeDistributedStore()
    require(
        store.setup(
            host,
            "P2PHANDSHAKE",
            0,
            16 << 20,
            "rdma",
            ",".join(NIC),
            f"{host}:{os.environ['MASTER_PORT']}",
        )
        == 0,
        "Store setup failed",
    )
    try:
        for _ in range(90):
            if set(lookup) <= all_keys():
                break
            time.sleep(1)
        manifest = {}
        for j in range(0, len(lookup), 128):
            batch = lookup[j : j + 128]
            table = store.batch_get_replica_desc(batch)
            for k in batch:
                copies = table[k]
                require(
                    len(copies) == 1 and copies[0].is_memory_replica(),
                    "Expected a single replica",
                )
                buf = copies[0].get_memory_descriptor().buffer_descriptor
                manifest[k] = [buf.transport_endpoint, buf.size]
        check_placement(lookup, manifest, storage)
        write(run / "seed/remote.json", manifest)
    finally:
        store.close()


def freeze(run, root):
    storage = os.environ["STORAGE_IP"]
    current = verify_segments(os.environ["INFERENCE_IP"], storage)
    manifest = snapshot(run)
    lookup = expected(run, root)
    check_placement(lookup, manifest, storage)
    chosen = {k: manifest[k] for k in lookup}
    require(chosen == load(run / "seed/remote.json"), "Changed replicas")
    write(run / "seed/segments.json", dict(segments=current))
    (run / "seed/keys.txt").write_text("".join(k + "\n" for k in sorted(lookup)))
    write(run / "seed/page_index.json", {k: i for i, k in enumerate(lookup)})
    write(Path(os.environ["RELAY_KV_PLACEMENT"]), chosen)
    folder = root / "snapshot"
    source, _ = verify(root)
    folder.mkdir()
    write(
        folder / "setup.json",
        dict(
            remote_pages=len(lookup),
            page_bytes=PAGE_BYTES,
            trace=TRACE,
            plan=source["plan"],
            frozen_after_warm=True,
        ),
    )
    write(folder / "prompts.json", list(anonymize(load(run / "plan.json")["prompts"])))
    write(folder / "warm_window.json", load(run / "seed/window.json"))
    compress(folder / "warm.jsonl.gz", lines(run / "seed/requests.jsonl"))
    inputs(root)
