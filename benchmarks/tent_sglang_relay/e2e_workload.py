import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from long_prefix import DECODE, PAGE, SUFFIX, encode, page_keys
from prefix_summary import PAGE_BYTES, require


WINDOWS = (
    (60, 2),
    (60, 8),
    (60, 10),
    (60, 12),
    (60, 14),
    (15, 16),
    (45, 8),
    (60, 12),
    (60, 10),
    (6, 18),
    (54, 8),
    (5, 20),
    (55, 8),
)
SIZES = (42, 48, 60, 48) * 30


def select_cases(rows):
    seen = set()
    cases = []
    candidates = sorted(enumerate(rows), key=lambda item: item[1]["timestamp"])
    for index, row in candidates:
        if row["timestamp"] >= 600_000:
            break
        hashes = row["hash_ids"][1:]
        if (
            row["input_length"] < (1 + max(SIZES)) * PAGE + SUFFIX
            or len(hashes) <= max(SIZES)
            or hashes[0] in seen
        ):
            continue
        seen.add(hashes[0])
        cases.append((index, hashes))
        if len(cases) == len(SIZES):
            break
    require(len(cases) == len(SIZES), "Not enough independent long prefixes")
    random.Random(27183).shuffle(cases)
    prompts = []
    for (index, hashes), pages in zip(cases, SIZES, strict=True):
        hashes = hashes[: pages + 1]
        _, digest = encode(hashes, pages)
        prompts.append(
            dict(trace_row=index, pages=pages, hash_ids=hashes, input_sha=digest)
        )
    return prompts


def rate_windows(rates):
    if rates is None:
        return WINDOWS
    require(len(rates) == 10, "Expected ten one-minute rate windows")
    require(
        all(
            type(rate) is int and rate > 0 and 60 * rate % len(SIZES) == 0
            for rate in rates
        ),
        "Custom minutes must contain whole 120-prompt cycles",
    )
    return tuple((60, rate) for rate in rates)


def arrivals(rates=None):
    yield from window_arrivals(rate_windows(rates))


def window_arrivals(windows):
    elapsed = 0
    sent = 0
    for seconds, rate in windows:
        for index in range(seconds * rate):
            yield dict(
                offset_ns=elapsed * 1_000_000_000 + index * 1_000_000_000 // rate,
                prompt=(sent + index) % len(SIZES),
            )
        sent += seconds * rate
        elapsed += seconds


def build_plan(trace, rates=None):
    raw = trace.read_bytes()
    prompts = select_cases(map(json.loads, raw.splitlines()))
    return dict(
        trace_sha256=hashlib.sha256(raw).hexdigest(),
        page_tokens=PAGE,
        suffix_tokens=SUFFIX,
        decode_tokens=DECODE,
        windows=[
            dict(seconds=seconds, rate=rate) for seconds, rate in rate_windows(rates)
        ],
        prompts=prompts,
        requests=list(arrivals(rates)),
    )


def verify_placement(prompts, placement, model, storage):
    keys = set()
    for prompt in prompts:
        pages = prompt["pages"]
        prefix = page_keys(prompt["hash_ids"][:pages], model)
        require(len(prefix) == pages, "Incomplete prompt prefix")
        for key in prefix:
            require(key not in keys, "Shared model page in independent workload")
            require(key in placement, f"Missing warmed page: {key}")
            endpoint, size = placement[key]
            require(
                endpoint.rsplit(":", 1)[0] == storage and size == PAGE_BYTES,
                f"Not a full remote page: {key}",
            )
            keys.add(key)
    return len(keys)


def main():
    parser = argparse.ArgumentParser(
        description="Plan SGLang arrivals without sending requests"
    )
    parser.add_argument("trace", type=Path)
    parser.add_argument(
        "--rates", type=int, nargs=10, help="Override pulses with ten one-minute rates"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--placement", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--storage")
    args = parser.parse_args()
    plan = build_plan(args.trace, args.rates)
    encoded = json.dumps(plan, separators=(",", ":")) + "\n"
    summary = dict(
        plan_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
        prompts_by_pages=Counter(prompt["pages"] for prompt in plan["prompts"]),
        requests_per_pass=len(plan["requests"]),
        unique_pages=sum(SIZES),
        kv_gib=sum(SIZES) * PAGE_BYTES / 2**30,
        windows=plan["windows"],
    )
    if args.placement:
        if not args.model or not args.storage:
            parser.error("--placement requires --model and --storage")
        summary["verified_remote_pages"] = verify_placement(
            plan["prompts"],
            json.loads(args.placement.read_text()),
            args.model,
            args.storage,
        )
    if args.output:
        with args.output.open("x") as output:
            output.write(encoded)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
