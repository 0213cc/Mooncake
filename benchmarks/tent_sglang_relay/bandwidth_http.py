"""Send the same two inputs as separate SGLang requests or as one input array."""

import asyncio
import json
import time
from bisect import bisect_right
from functools import lru_cache

from bandwidth_arrivals import BATCH_SHAPES, COUNT, DECODE, jobs, require
from bandwidth_open import NS, schedule
from e2e_formal import BacklogGuard
from replay import Stream


@lru_cache(maxsize=60)
def combine(first, second):
    a, b = json.loads(first), json.loads(second)
    ids = [a.pop("input_ids"), b.pop("input_ids")]
    require(a == b and a["stream"] and all(ids), "Incompatible generation parameters")
    return json.dumps(dict(input_ids=ids, **a), separators=(",", ":")).encode()


def calls(items, shape):
    """Create all HTTP bodies outside the timed pass."""
    require(shape in BATCH_SHAPES, "Expected both API modes")
    stream = iter(jobs(items, shape))
    for offset, length, body, first in stream:
        t, other, second_body, second = next(stream)
        require(
            length == other == DECODE
            and t == offset
            and first["index"] + 1 == second["index"]
            and first["spacing"] == second["spacing"],
            "Unpaired submission",
        )
        if first["spacing"] == "B":
            yield offset, combine(body, second_body), [first, second]
        else:
            yield offset, body, [first]
            yield t, second_body, [second]


def consume(streams, raw):
    """Validate cumulative SSE frames, keeping each input's own token clock."""
    if not raw.startswith(b"data:"):
        return False
    event = raw[5:].strip()
    if event == b"[DONE]":
        require(all(s.done for s in streams), "Missing terminal frame")
        return True
    frame = json.loads(event)
    require("error" not in frame, "Generation error")
    i = frame["index"] if len(streams) > 1 else frame.get("index", 0)
    require(type(i) is int and 0 <= i < len(streams), "Invalid response index")
    stream = streams[i]
    require(not stream.done, "Extra frame for finished stream")
    # The non-incremental SGLang producer can enqueue a reference to a list
    # that grows before the batch multiplexer's HTTP serialization. Keep the
    # entire list as a commitment, but only time tokens declared at this step.
    meta = frame["meta_info"]
    rid = meta["id"]
    require(isinstance(rid, str) and rid, "Missing stream ID")
    require(
        getattr(stream, "response_id", rid) == rid
        and all(
            getattr(other, "response_id", None) != rid
            for other in streams
            if other is not stream
        ),
        "Changed or reused response ID",
    )
    stream.response_id = rid
    count = meta["completion_tokens"]
    tokens = frame["output_ids"]
    prefix = getattr(stream, "observed_prefix", [])
    finished = bool(meta.get("finish_reason"))
    require(
        type(count) is int
        and stream.count < count <= DECODE
        and isinstance(tokens, list)
        and count <= len(tokens) <= DECODE
        and all(type(token) is int and token >= 0 for token in tokens)
        and tokens[: len(prefix)] == prefix
        and (not finished or count == len(tokens) == DECODE),
        "Invalid cumulative token sequence",
    )
    stream.observed_prefix = tokens
    stream.row.setdefault("frame_counts", []).append([count, len(tokens)])
    if len(tokens) > count:
        frame["output_ids"] = tokens[:count]
        raw = b"data: " + json.dumps(frame).encode()
    stream.consume(raw)
    if finished:
        require(stream.output_ids == tokens, "Final token sequence mismatch")
        stream.done = True
        stream.finish(DECODE)
        stream.row["end_ns"] = time.time_ns()
    return False


async def send(session, url, body, labels, due, output):
    streams = [Stream(label, due) for label in labels]
    start, stamp = time.monotonic(), time.time_ns()
    for stream in streams:
        stream.start = start
        stream.row.update(
            send_ns=stamp, lag_ms=1000 * (start - due), http_inputs=len(streams)
        )
    async with session.post(url, data=body, trace_request_ctx=(streams, due)) as res:
        require(res.status == 200, f"HTTP {res.status}")
        async for raw in res.content:
            if consume(streams, raw):
                break
        else:
            raise ValueError("Missing SSE end marker")
    for stream in streams:
        output.write(json.dumps(stream.row, allow_nan=False) + "\n")
    return len(streams)


async def on_chunk(session, context, params):
    streams, due = context.trace_request_ctx
    stamp, lag = time.time_ns(), 1000 * (time.monotonic() - due)
    for stream in streams:
        require("body_sent_ns" not in stream.row, "Unexpected split request body")
        stream.row.update(body_sent_ns=stamp, body_lag_ms=lag)


async def replay(port, plan, shape, output):
    import aiohttp

    queue = list(calls(schedule(plan), shape))
    due = [t for t, _, labels in queue for _ in labels]
    require(
        len(queue) == 3 * COUNT and len(due) == 4 * COUNT and due == sorted(due),
        "Unexpected call plan",
    )
    trace = aiohttp.TraceConfig()
    trace.on_request_chunk_sent.append(on_chunk)
    guard = BacklogGuard(80)
    url = f"http://127.0.0.1:{port}/generate"
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0, force_close=True),
        trace_configs=[trace],
        timeout=aiohttp.ClientTimeout(total=1800),
        headers={"Content-Type": "application/json"},
    ) as session:
        origin = time.monotonic() + 0.5
        start_ns = time.time_ns() + round((origin - time.monotonic()) * NS)
        pending = set()
        started = completed = next_report = 0
        try:
            while started < len(queue) or pending:
                now = time.monotonic() - origin
                while started < len(queue) and queue[started][0] <= now:
                    t, body, labels = queue[started]
                    pending.add(
                        asyncio.create_task(
                            send(session, url, body, labels, origin + t, output)
                        )
                    )
                    started += 1
                remaining = bisect_right(due, now) - completed
                guard.observe(now, remaining)
                if now >= next_report:
                    print(
                        f"{now:.1f}s complete={completed} pending={remaining}",
                        flush=True,
                    )
                    next_report += 30
                timeout = 0.1
                if started < len(queue):
                    timeout = min(
                        timeout, max(0, queue[started][0] + origin - time.monotonic())
                    )
                if pending:
                    ready, pending = await asyncio.wait(
                        pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
                    )
                    completed += sum(task.result() for task in ready)
                else:
                    await asyncio.sleep(timeout)
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
    require(completed == len(due), "Incomplete responses")
    return dict(
        start_ns=start_ns,
        requests=completed,
        http_calls=started,
        client=aiohttp.__version__,
        guard=guard.report(),
    )


def check_http(rows, clock):
    require(clock["http_calls"] == 3 * COUNT, "Wrong number of HTTP calls")
    for r in rows:
        counts = r["frame_counts"]
        require(
            counts
            and counts[0][0] == r["first_chunk_tokens"] == 1
            and counts[-1] == [DECODE, DECODE]
            and all(0 < n <= k <= DECODE for n, k in counts)
            and all(n < m and k <= v for (n, k), (m, v) in zip(counts, counts[1:])),
            "Invalid stream counts",
        )
    for x, y in zip(rows[::2], rows[1::2], strict=True):
        width = 2 if x["spacing"] == "B" else 1
        require(x["http_inputs"] == y["http_inputs"] == width, "Wrong API mode")
        if width == 2:
            require(
                all(
                    x[k] == y[k]
                    for k in ("send_ns", "body_sent_ns", "lag_ms", "body_lag_ms")
                ),
                "Inputs in a single call have different dispatch times",
            )
