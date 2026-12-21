import argparse
import asyncio
import hashlib
import json
import os
import re
import time
from bisect import bisect_right
from pathlib import Path
from urllib.request import urlopen

from adaptive_preflight import verify_queue_probe
from e2e_pilot import check_setup, prepare, receive_bytes
from e2e_workload import build_plan, verify_placement
from evidence import inspect, routes
from long_prefix import DECODE, snapshot
from monitor import donor_tx
from prefix_summary import require, verify_page_check
from replay import run_async


ARMS = {"direct4": "four-direct", "offline": "four-offline", "queue": "four-queue"}
PLAN_SHA256 = "06160970487701d3ca13cf67a643c9a3629fe0bccf73ff8878b283a194b8cc13"


def frozen(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"Changed input: {path}")
    return json.loads(raw)


def write_once(path, data):
    with path.open("x") as output:
        json.dump(data, output, allow_nan=False)
        output.write("\n")


def check_placement(root, plan, create=False):
    manifest = Path(os.environ["RELAY_KV_PLACEMENT"])
    if create:
        actual = snapshot(root)
    else:
        original = json.loads(manifest.read_text())
        actual = inspect(root / "holder", set(original))
        require(actual == original, "Warm replica changed")
    pages = verify_placement(
        plan["prompts"], actual, os.environ["MODEL_PATH"], os.environ["STORAGE_IP"]
    )
    if create:
        write_once(manifest, actual)
    print(
        f"Verified {pages} complete remote pages in {len(actual)} objects", flush=True
    )


def schedule(plan):
    items = prepare(plan["prompts"])
    result = []
    for index, request in enumerate(plan["requests"]):
        body, metadata = items[request["prompt"]]
        offset = request["offset_ns"]
        result.append(
            (offset / 1e9, DECODE, body, dict(metadata, index=index, offset_ns=offset))
        )
    return result


class Ledger:
    def __init__(self, output):
        self.output = output
        self.completed = 0
        self.error = None

    def write(self, line):
        self.output.write(line)
        self.completed += 1
        if self.error is None:
            self.error = json.loads(line).get("error")


class BacklogGuard:
    """Report the original overload event even when continuing for diagnosis."""

    def __init__(self, limit):
        if limit not in (40, 80):
            raise ValueError("Unexpected backlog limit")
        self.limit = limit
        self.since = {40: None, 80: None}
        self.first = None
        self.peak = 0

    def observe(self, elapsed, pending):
        self.peak = max(self.peak, pending)
        for threshold in self.since:
            if pending <= threshold:
                self.since[threshold] = None
            elif self.since[threshold] is None:
                self.since[threshold] = elapsed
            elif elapsed - self.since[threshold] >= 10:
                if self.first is None:
                    self.first = elapsed
                    print(
                        f"Persistent backlog at {elapsed:.3f}s, pending={pending}",
                        flush=True,
                    )
                require(threshold < self.limit, "Persistent backlog")

    def report(self):
        return dict(limit=self.limit, first_overload_s=self.first, peak=self.peak)


async def replay(port, jobs, output):
    import aiohttp

    due = [job[0] for job in jobs]
    ledger = Ledger(output)
    origin = time.monotonic() + 0.5
    start_ns = time.time_ns() + round((origin - time.monotonic()) * 1e9)
    client = asyncio.create_task(run_async(port, jobs, origin, ledger))
    guard = BacklogGuard(int(os.environ.get("TENT_REPLAY_BACKLOG_LIMIT", "40")))
    next_report = 0
    while not client.done():
        await asyncio.wait([client], timeout=0.1)
        elapsed = time.monotonic() - origin
        pending = bisect_right(due, elapsed) - ledger.completed
        if elapsed >= next_report:
            print(
                f"{elapsed:.1f}s complete={ledger.completed} pending={pending}",
                flush=True,
            )
            next_report += 30
        require(not ledger.error, str(ledger.error))
        guard.observe(elapsed, pending)
    rows = await client
    require(len(rows) == len(jobs) and not ledger.error, "Incomplete pass")
    return dict(
        start_ns=start_ns,
        end_ns=max(row["end_ns"] for row in rows),
        requests=len(rows),
        client=aiohttp.__version__,
        **({"guard": guard.report()} if guard.limit == 80 else {}),
    )


def counters():
    return dict(
        ns=time.time_ns(),
        rx=receive_bytes(),
        donor_tx=[donor_tx(rank) for rank in (0, 1)],
    )


def check_content(root, receiver, profile):
    directory = root / receiver
    reference = json.loads((root / "direct4/byte-0.json").read_text())["page_sha256"]
    require(len(reference) == 48, "Wrong content sample size")
    for rank in (0, 1):
        log = directory / f"byte-{rank}.log"
        check = json.loads((directory / f"byte-{rank}.json").read_text())
        check["relay_admissions"] = routes(log, 0, time.time_ns(), "2301")
        verify_page_check(receiver, rank, check, reference)
        if receiver != "direct4":
            with log.open() as stream:
                planned = verify_queue_probe(
                    stream, rank, dict(profile, adjust=receiver == "queue")
                )
            require(planned > 0, "Content check did not exercise relay")
        write_once(directory / f"checked-{rank}.json", check)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["warm", "freeze", *ARMS])
    args = parser.parse_args()
    root = Path(os.environ["RELAY_ROOT"])
    plan = frozen(root / "plan.json", PLAN_SHA256)
    require(plan == build_plan(root / "conversation_trace.jsonl"), "Plan mismatch")
    if args.phase == "freeze":
        check_placement(root, plan, create=True)
        return
    warm = args.phase == "warm"
    receiver = "direct4" if warm else args.phase
    directory = root / ("seed" if warm else receiver)
    profile = frozen(
        Path(os.environ["RELAY_QUEUE_PROFILE"]),
        os.environ["RELAY_QUEUE_PROFILE_SHA256"],
    )
    setup_args = (
        root,
        warm,
        receiver,
        ARMS[receiver],
        None if receiver == "direct4" else profile,
    )
    setup = check_setup(*setup_args)
    if warm:
        with urlopen(
            os.environ["MASTER_ADMIN"] + "/get_all_keys", timeout=10
        ) as response:
            keys = response.read().decode().splitlines()
            require(
                all(
                    re.fullmatch(r"sglang_mooncake_store_warmup_key[0-9a-f]{32}", key)
                    for key in keys
                ),
                "Unexpected Store object before warm-up",
            )
    else:
        check_content(root, receiver, profile)
        check_placement(root, plan)
    jobs = schedule(plan)
    port = int(os.environ["PORT_A" if warm else "PORT_B"])
    write_once(directory / "setup.json", setup)
    before = counters()
    with (directory / "requests.jsonl").open("x", buffering=1) as output:
        window = asyncio.run(replay(port, jobs, output))
    after = counters()
    window.update(phase=args.phase, before=before, after=after, plan_sha256=PLAN_SHA256)
    write_once(directory / "window.json", window)
    if not warm:
        check_placement(root, plan)
    write_once(directory / "after.json", check_setup(*setup_args))
    print(args.phase, "done", json.dumps(window), flush=True)


if __name__ == "__main__":
    main()
