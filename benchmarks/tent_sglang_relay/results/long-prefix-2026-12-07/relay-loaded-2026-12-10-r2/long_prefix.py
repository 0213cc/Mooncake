import argparse
import hashlib
import http.client
import json
import os
import random
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from evidence import inspect
from monitor import sample
from replay import Stream, block, generate


TIERS = (8, 16, 24)
PAGE = 512
DEPTH = 60
SUFFIX = 32
DECODE = 8


def candidates(trace):
    selected = {}
    branches = set()
    for index, line in enumerate(trace.read_text().splitlines()):
        row = json.loads(line)
        if row["timestamp"] >= 600000 or row["input_length"] < DEPTH * PAGE + SUFFIX:
            continue
        hashes = row["hash_ids"][: DEPTH + 1]
        branch = tuple(hashes[:2])
        if branch not in branches and len(hashes) == DEPTH + 1:
            selected[index] = hashes
            branches.add(branch)
        if len(selected) == 16:
            return selected
    raise ValueError("Too few distinct trace branches")


def page_keys(hashes, model):
    digest = b""
    keys = []
    for value in hashes[:DEPTH]:
        digest = hashlib.sha256(digest + struct.pack("<512I", *block(value))).digest()
        keys.append(f'{model.replace("/", "-")}_{digest.hex()}_cp0_pp0_k')
    return keys


def snapshot(root):
    previous = set()
    stable = 0
    for attempt in range(90):
        with urlopen(
            os.environ["MASTER_ADMIN"] + "/get_all_keys", timeout=10
        ) as response:
            keys = set(response.read().decode().splitlines())
        stable = stable + 1 if keys == previous else 0
        if keys and stable >= 5:
            return inspect(root / "holder", keys)
        previous = keys
        time.sleep(1)
    raise RuntimeError("Warm snapshot did not settle")


def encode(hashes, pages):
    tokens = [token for value in hashes[:pages] for token in block(value)]
    tokens.extend(block(hashes[pages])[:SUFFIX])
    digest = hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()
    payload = dict(
        input_ids=tokens,
        stream=True,
        sampling_params=dict(temperature=0, max_new_tokens=DECODE, ignore_eos=True),
    )
    return json.dumps(payload, separators=(",", ":")).encode(), digest


def checked_request(port, item):
    body, metadata = item
    row = generate(port, body, DECODE, time.monotonic(), metadata)
    if "error" in row or row["prompt_tokens"] != metadata["pages"] * PAGE + SUFFIX:
        raise RuntimeError(f"Invalid response: {row}")
    return row


def cumulative_frame(stream, frame):
    count = frame["meta_info"]["completion_tokens"]
    tokens = frame["output_ids"]
    if not stream.count <= count <= DECODE or len(tokens) < count:
        raise ValueError(f"Invalid cumulative stream: count={count}, ids={tokens}")
    if tokens[: stream.count] != stream.output_ids:
        raise ValueError("A delivered output token changed")
    if frame["meta_info"].get("finish_reason") and len(tokens) != count:
        raise ValueError("Terminal output count disagrees with token IDs")
    stream.frame = frame
    if count > stream.count:
        stream.last = time.monotonic()
        if stream.first is None:
            stream.first = stream.last
            stream.row["first_chunk_tokens"] = count
        stream.output_ids = tokens[:count]
        stream.count = count


def batch_request(port, items):
    payloads = [json.loads(body) for body, _ in items]
    batch = dict(payloads[0], input_ids=[payload["input_ids"] for payload in payloads])
    body = json.dumps(batch, separators=(",", ":")).encode()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    streams = [Stream(metadata, time.monotonic()) for _, metadata in items]
    start = time.monotonic()
    send_ns = time.time_ns()
    finished = {}
    for stream in streams:
        stream.start = start
        stream.row.update(send_ns=send_ns, lag_ms=0)
    try:
        connection.request(
            "POST", "/generate", body, {"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(400)!r}")
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            event = raw[5:].strip()
            if event == b"[DONE]":
                break
            frame = json.loads(event)
            index = frame["index"]
            cumulative_frame(streams[index], frame)
            if frame["meta_info"].get("finish_reason") and index not in finished:
                finished[index] = (time.monotonic(), time.time_ns())
        else:
            raise RuntimeError("Batch stream ended without DONE")
        for index, stream in enumerate(streams):
            end, end_ns = finished[index]
            stream.done = True
            stream.finish(DECODE)
            stream.row.update(e2e_ms=(end - start) * 1000, end_ns=end_ns)
        return [stream.row for stream in streams]
    finally:
        connection.close()


def item_for(branches, case, **labels):
    body, digest = encode(branches[case["trace_row"]], case["pages"])
    return body, dict(case, input_sha=digest, **labels)


def choose(branches, placements, model, remote_ip):
    cases = []
    for index, hashes in branches.items():
        remote = 0
        found = []
        for pages, key in enumerate(page_keys(hashes, model), 1):
            if key not in placements:
                break
            endpoint, size = placements[key]
            if size != 27 * 589824:
                raise ValueError(f"Unexpected page size for {key}")
            remote += endpoint.rsplit(":", 1)[0] == remote_ip
            if remote in TIERS and len(found) == TIERS.index(remote):
                found.append(dict(trace_row=index, pages=pages, target=remote))
        if len(found) == len(TIERS):
            cases.extend(found)
        if len(cases) == 12 * len(TIERS):
            return cases
    raise RuntimeError(f"Only {len(cases) // len(TIERS)} complete trace branches")


def warm(root, branches):
    seed = root / "seed"
    port = int(os.environ["PORT_A"])
    with (seed / "warm.jsonl").open("x", buffering=1) as log:
        for index in branches:
            case = dict(trace_row=index, pages=DEPTH)
            print(
                json.dumps(
                    checked_request(port, item_for(branches, case, phase="candidate"))
                ),
                file=log,
            )
        placements = snapshot(root)
        cases = choose(
            branches, placements, os.environ["MODEL_PATH"], os.environ["STORAGE_IP"]
        )
        for case in cases:
            print(
                json.dumps(
                    checked_request(port, item_for(branches, case, phase="exact"))
                ),
                file=log,
            )
    final = snapshot(root)
    if any(final.get(key) != value for key, value in placements.items()):
        raise ValueError("Candidate replica placement changed")
    (seed / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    (seed / "keys.txt").write_text("".join(key + "\n" for key in sorted(final)))
    Path(os.environ["RELAY_KV_PLACEMENT"]).write_text(json.dumps(final))


def schedule(cases, paired, rounds):
    groups = []
    for tier in TIERS:
        members = [case for case in cases if case["target"] == tier]
        width = 2 if paired else 1
        if len(members) % width:
            raise ValueError("Incomplete pair")
        groups.extend(
            members[offset : offset + width] for offset in range(0, len(members), width)
        )
    order = []
    for repeat in range(rounds):
        ordered = groups.copy()
        random.Random(27183 + repeat).shuffle(ordered)
        order.extend((repeat, members) for members in ordered)
    return order


def measure(root, directory, branches, phase, rounds):
    port = int(os.environ["PORT_B"])
    cases = json.loads((root / "seed/cases.json").read_text())
    flush = Request(f"http://127.0.0.1:{port}/flush_cache?timeout=30", method="POST")
    paired = phase == "pairs"
    with urlopen(flush, timeout=45):
        pass
    prime = checked_request(port, item_for(branches, cases[1], phase="prime"))
    (directory / f"{phase}-prime.json").write_text(json.dumps(prime) + "\n")
    monitoring = argparse.Namespace(
        nics=[f"mlx5_{index}" for index in range(4, 8)],
        ports=[int(os.environ["PORT_A"]), port],
    )
    before = sample(monitoring)
    (directory / f"{phase}-before.json").write_text(json.dumps(before) + "\n")
    with ThreadPoolExecutor(max_workers=2) as pool, (directory / f"{phase}.jsonl").open(
        "x", buffering=1
    ) as log:
        for group, (repeat, members) in enumerate(schedule(cases, paired, rounds)):
            with urlopen(flush, timeout=45) as response:
                if response.status != 200:
                    raise RuntimeError("Device cache flush failed")
            items = [
                item_for(branches, case, group=group, repeat=repeat) for case in members
            ]
            results = (
                batch_request(port, items)
                if paired
                else [pool.submit(checked_request, port, items[0]).result()]
            )
            for row in results:
                print(json.dumps(row), file=log)
    (directory / f"{phase}-after.json").write_text(
        json.dumps(sample(monitoring)) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("warm", "singles", "pairs"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    root = Path(os.environ["RELAY_ROOT"])
    branches = candidates(root / "conversation_trace.jsonl")
    if args.phase == "warm":
        warm(root, branches)
    else:
        measure(root, args.directory, branches, args.phase, args.rounds)
