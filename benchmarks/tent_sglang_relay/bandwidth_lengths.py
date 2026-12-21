"""Single-input SGLang workload with matched 4 req/s and 396 pages/s controls."""

import hashlib
import json
import random
import struct
from collections import Counter

from bandwidth_open import DECODE, NS, PAGE, PAGE_BYTES, SUFFIX, TRACE, require
from long_prefix import encode
from replay import block

LENGTHS = (90, 108) * 30
RATES = {"L": 4, "H": 4, "U": 8}
SHAPES = ("LHUUHL", "HULLUH", "ULHHLU", "LUHHUL", "HLUULH", "UHLLHU")
SECONDS = 60
DURATION = 6 * SECONDS


def select(rows):
    candidates = sorted(enumerate(rows), key=lambda item: item[1]["timestamp"])
    rng = random.Random(27183)
    chosen = {}
    seen = set()
    for n in (108, 90):
        matches = []
        for j, r in candidates:
            if r["timestamp"] >= 600_000:
                break
            ids = r["hash_ids"][1:]
            if (
                r["input_length"] < (n + 1) * PAGE + SUFFIX
                or len(ids) <= n
                or ids[0] in seen
            ):
                continue
            seen.add(ids[0])
            matches.append((j, ids[: n + 1]))
            if len(matches) == 30:
                break
        require(len(matches) == 30, "Not enough distinct prefixes")
        rng.shuffle(matches)
        chosen[n] = iter(matches)
    for n in LENGTHS:
        j, ids = next(chosen[n])
        yield n, j, ids


def plan(trace):
    data = trace.read_bytes()
    require(hashlib.sha256(data).hexdigest() == TRACE, "Changed trace")
    prompts = []
    for n, j, ids in select(map(json.loads, data.splitlines())):
        prompts.append(
            dict(
                trace_row=j,
                pages=n,
                hash_ids=ids,
                input_sha=encode(ids, n)[1],
                half_sha=encode(ids, n // 2)[1],
            )
        )
    return dict(
        trace=TRACE,
        page_tokens=PAGE,
        suffix_tokens=SUFFIX,
        decode_tokens=DECODE,
        shapes=list(SHAPES),
        prompts=prompts,
    )


def keys(prompts, model):
    """Include the full prefix. The earlier trace helper stops at 60 pages."""
    result = []
    for p, n in zip(prompts, LENGTHS, strict=True):
        require(p["pages"] == n and len(p["hash_ids"]) == n + 1, "Wrong prefix length")
        digest = b""
        for h in p["hash_ids"][:n]:
            digest = hashlib.sha256(digest + struct.pack("<512I", *block(h))).digest()
            result.append(f'{model.replace("/", "-")}_{digest.hex()}_cp0_pp0_k')
    require(len(set(result)) == sum(LENGTHS), "Shared KV page")
    return result


def anonymize(prompts):
    first = 0
    for i, (p, n) in enumerate(zip(prompts, LENGTHS, strict=True)):
        yield dict(
            prompt=i,
            trace_row=p["trace_row"],
            input_sha=p["input_sha"],
            half_sha=p["half_sha"],
            pages=n,
            keys=list(range(first, first + n)),
        )
        first += n


def requests(shape):
    require(shape == "warm" or shape in SHAPES, "Unknown length schedule")
    index = 0
    for i, code in enumerate("A" if shape == "warm" else shape):
        rate = 1 if code == "A" else RATES[code]
        for j in range(rate * SECONDS):
            prompt = j % len(LENGTHS)
            pages = LENGTHS[prompt] // (2 if code in "HU" else 1)
            yield dict(
                index=index,
                window=i,
                spacing=code,
                prompt=prompt,
                pages=pages,
                offset_ns=(SECONDS * i * NS) + (j * NS // rate),
            )
            index += 1


def jobs(prompts, shape):
    bodies = {}
    for metadata in requests(shape):
        i, n = metadata["prompt"], metadata["pages"]
        if (i, n) not in bodies:
            p = prompts[i]
            body, digest = encode(p["hash_ids"], n)
            require(
                digest == p["input_sha" if n == p["pages"] else "half_sha"],
                "Unexpected prompt",
            )
            bodies[i, n] = (body, digest)
        body, digest = bodies[i, n]
        yield metadata["offset_ns"] / NS, DECODE, body, dict(metadata, input_sha=digest)


def audit(rows, cases, shape):
    rows.sort(key=lambda r: r["index"])
    for r, spec in zip(rows, requests(shape), strict=True):
        p = cases[spec["prompt"]]
        require(
            all(r[k] == v for k, v in spec.items())
            and r["input_sha"]
            == p["input_sha" if spec["pages"] == p["pages"] else "half_sha"]
            and r["prompt_tokens"] == r["pages"] * PAGE + SUFFIX
            and "error" not in r
            and r["finish"]["type"] == "length"
            and r["output_tokens"] == DECODE
            and r["first_chunk_tokens"] == 1
            and r["retractions"] == 0
            and len(r["output_sha"]) == 64
            and 0 < r["ttft_ms"] <= r["e2e_ms"]
            and r["queue_s"] >= 0
            and r["send_ns"] <= r["body_sent_ns"] <= r["end_ns"],
            "Unexpected input, incomplete response or invalid timing",
        )
        r.update(
            queue_ms=1000 * r["queue_s"],
            scheduled_ttft_ms=r["ttft_ms"] + r["lag_ms"],
            remote_bytes=0,
            group=None,
        )
    return rows


def demand(rows, cases):
    result = Counter()
    for r in rows:
        result.update(
            dict.fromkeys(cases[r["prompt"]]["keys"][: r["pages"]], PAGE_BYTES)
        )
    return result
