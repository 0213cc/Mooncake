import argparse
import asyncio
import hashlib
import http.client
import math
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Lock


@lru_cache(maxsize=8192)
def block(block_id):
    generator = random.Random(f"tent-sgl-formal:{block_id}")
    return generator.choices(range(1000, 30000), k=512)


def prepare(trace):
    samples = []
    for index, line in enumerate(trace.read_text().splitlines()):
        row = json.loads(line)
        if row["timestamp"] >= 600000 or not 2048 <= row["input_length"] <= 8192:
            continue
        ids = [token for value in row["hash_ids"] for token in block(value)]
        ids = ids[: row["input_length"]]
        if len(ids) != row["input_length"]:
            raise ValueError(f"Incomplete trace row {index}")
        length = min(row["output_length"], 16)
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        payload = dict(
            input_ids=ids,
            stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=length, ignore_eos=True),
        )
        samples.append((index, row["timestamp"] / 1000, length, digest, payload))
    return samples


class Stream:
    def __init__(self, metadata, due):
        self.start = time.monotonic()
        self.row = dict(
            metadata, send_ns=time.time_ns(), lag_ms=1000 * (self.start - due)
        )
        self.first = None
        self.last = None
        self.count = 0
        self.output_ids = []
        self.frame = {}
        self.done = False

    def consume(self, raw):
        if not raw.startswith(b"data:"):
            return
        event = raw[5:].strip()
        if event == b"[DONE]":
            self.done = True
            return
        self.frame = json.loads(event)
        if "error" in self.frame:
            raise ValueError(str(self.frame["error"]))
        count = self.frame["meta_info"].get("completion_tokens", 0)
        if count > self.count:
            tokens = self.frame.get("output_ids")
            if not isinstance(tokens, list):
                raise ValueError("Missing streamed token IDs")
            if len(tokens) == count and tokens[: self.count] == self.output_ids:
                self.output_ids = tokens.copy()
            elif len(tokens) == count - self.count:
                self.output_ids.extend(tokens)
            else:
                raise ValueError("Inconsistent streamed token IDs")
            self.last = time.monotonic()
            if self.first is None:
                self.first = self.last
                self.row["first_chunk_tokens"] = count
            self.count = count

    def finish(self, length):
        final = self.frame.get("meta_info", {})
        if (
            not self.done
            or self.first is None
            or self.count != length
            or not final.get("finish_reason")
        ):
            raise ValueError(
                f"Incomplete stream: done={self.done}, tokens={self.count}/{length}"
            )
        self.row.update(
            ttft_ms=(self.first - self.start) * 1000,
            e2e_ms=(time.monotonic() - self.start) * 1000,
            tpot_ms=(self.last - self.first) * 1000 / (self.count - 1)
            if self.count > 1
            else None,
            output_tokens=self.count,
            cached_tokens=final.get("cached_tokens", 0),
            cache=final.get("cached_tokens_details"),
            queue_s=final.get("queue_time"),
            forward_entry_s=final.get("forward_entry_time"),
            retractions=final.get("num_retractions"),
            prompt_tokens=final["prompt_tokens"],
            finish=final["finish_reason"],
            output_sha=hashlib.sha256(json.dumps(self.output_ids).encode()).hexdigest(),
        )


def outcome(row):
    error = row.get("error")
    if error is None:
        return "completed"
    if error == "TimeoutError()":
        return "timeout"
    if re.fullmatch(
        r"ValueError\('Incomplete stream: done=True, tokens=0/\d+'\)", error
    ):
        return "empty_stream"
    partial = re.fullmatch(
        r"ValueError\('Incomplete stream: done=True, tokens=(\d+)/(\d+)'\)", error
    )
    if partial and 0 < int(partial[1]) < int(partial[2]):
        return "partial_stream"
    return "unexpected_error"


def generate(port, body, length, due, metadata):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    stream = Stream(metadata, due)
    try:
        connection.request(
            "POST", "/generate", body, {"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}: {response.read(400)!r}")
        for raw in response:
            stream.consume(raw)
            if stream.done:
                break
        stream.finish(length)
    except Exception as error:
        stream.row["error"] = repr(error)
    finally:
        stream.row["end_ns"] = time.time_ns()
        connection.close()
    return stream.row


def arrivals(samples, phase, seconds, rate, trace_offset=0):
    if trace_offset:
        samples = sorted(
            (
                (index, (offset - trace_offset) % 600, length, digest, payload)
                for index, offset, length, digest, payload in samples
            ),
            key=lambda row: row[1],
        )
    period = seconds if phase == "seed" else len(samples) / rate
    for cycle in range(math.ceil(seconds / period)):
        for index, offset, length, digest, payload in samples:
            due = (cycle + offset / 600) * period
            if due >= seconds:
                return
            yield cycle, index, due, length, digest, payload


def jobs(args, samples, instance):
    for cycle, index, offset, length, digest, payload in arrivals(
        samples,
        "repeat" if args.matched_arrivals else args.phase,
        args.seconds,
        args.rate,
        args.trace_offset,
    ):
        rid = f"{args.label}-{cycle}-{index}"
        body = json.dumps(dict(payload, rid=rid), separators=(",", ":")).encode()
        metadata = dict(
            index=index,
            cycle=cycle,
            instance=instance,
            input_sha=digest,
            phase=args.phase,
            scheduled_s=offset,
            rid=rid,
        )
        yield offset, length, body, metadata


def serial_check(samples, port, directory, count):
    if not 1 <= count <= len(samples):
        raise ValueError("Invalid number of serial checks")
    with (directory / "serial.jsonl").open("x", buffering=1) as output:
        for number in range(count):
            index, _, length, digest, payload = samples[number * len(samples) // count]
            metadata = dict(index=index, input_sha=digest, instance="B")
            row = generate(
                port,
                json.dumps(dict(payload, rid=f"serial-{index}")).encode(),
                length,
                time.monotonic(),
                metadata,
            )
            if "error" in row:
                raise ValueError(row["error"])
            print(json.dumps(row), file=output)


async def run_async(port, schedule, origin, output):
    import aiohttp

    async def generate_async(session, body, length, due, metadata):
        stream = Stream(metadata, due)
        try:
            async with session.post(
                f"http://127.0.0.1:{port}/generate",
                data=body,
                trace_request_ctx=(stream.row, due),
            ) as response:
                if response.status != 200:
                    raise ValueError(
                        f"HTTP {response.status}: {await response.content.read(400)!r}"
                    )
                async for raw in response.content:
                    stream.consume(raw)
                    if stream.done:
                        break
                stream.finish(length)
        except Exception as error:
            stream.row["error"] = repr(error)
        stream.row["end_ns"] = time.time_ns()
        output.write(json.dumps(stream.row) + "\n")
        return stream.row

    async def chunk_sent(session, context, params):
        row, due = context.trace_request_ctx
        row["body_sent_ns"] = time.time_ns()
        row["body_lag_ms"] = 1000 * (time.monotonic() - due)

    trace = aiohttp.TraceConfig()
    trace.on_request_chunk_sent.append(chunk_sent)
    timeout = aiohttp.ClientTimeout(total=1800)
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(
        connector=connector,
        trace_configs=[trace],
        timeout=timeout,
        headers={"Content-Type": "application/json"},
    ) as session:
        tasks = []
        for offset, length, body, metadata in schedule:
            due = origin + offset
            await asyncio.sleep(max(0, due - time.monotonic()))
            tasks.append(
                asyncio.create_task(
                    generate_async(session, body, length, due, metadata)
                )
            )
        return await asyncio.gather(*tasks)


def run(args):
    samples = prepare(args.trace)
    if not samples or args.seconds <= 0 or args.rate <= 0 or args.workers <= 0:
        raise ValueError("Expected trace inputs and positive timing parameters")
    if not 0 <= args.trace_offset < 600 or (args.phase == "seed" and args.trace_offset):
        raise ValueError(
            "Trace offsets apply only to repeated arrivals and must be in [0, 600)"
        )
    instance = "A" if args.phase == "seed" else "B"
    port = args.ports[0 if instance == "A" else 1]
    if args.serial_check:
        if instance != "B":
            raise ValueError("Serial checks run on the receiver")
        return serial_check(samples, port, args.directory, args.serial_check)
    if args.async_client:
        __import__("aiohttp")
    lock = Lock()
    with (args.directory / f"{args.label}.jsonl").open("x", buffering=1) as output:

        def record(ready):
            with lock:
                output.write(json.dumps(ready.result()) + "\n")

        origin = time.monotonic()
        epoch = time.time_ns()
        schedule = jobs(args, samples, instance)
        if args.async_client:
            rows = asyncio.run(run_async(port, schedule, origin, output))
        else:
            futures = []
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for offset, length, body, metadata in schedule:
                    due = origin + offset
                    time.sleep(max(0, due - time.monotonic()))
                    future = pool.submit(generate, port, body, length, due, metadata)
                    futures.append(future)
                    future.add_done_callback(record)
            rows = [future.result() for future in futures]
        time.sleep(max(0, origin + args.seconds - time.monotonic()))
        errors = sum("error" in row for row in rows)
        (args.directory / f"{args.label}-window.json").write_text(
            json.dumps(
                dict(
                    phase=args.phase,
                    start_ns=epoch,
                    end_ns=time.time_ns(),
                    offered_s=args.seconds,
                    requests=len(rows),
                    errors=errors,
                    instance=instance,
                    rate=args.rate,
                    trace_offset=args.trace_offset,
                    client="aiohttp" if args.async_client else "threads",
                )
            )
        )
        if errors and not (
            args.async_client
            and args.phase == "repeat"
            and all(outcome(row) != "unexpected_error" for row in rows)
        ):
            raise RuntimeError(f"{errors} failed requests in {args.label}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--ports", type=int, nargs=2, required=True)
    parser.add_argument("--phase", required=True, choices=("seed", "repeat"))
    parser.add_argument("--label", required=True)
    parser.add_argument("--rate", type=float, default=1)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--workers", type=int, default=192)
    parser.add_argument("--async-client", action="store_true")
    parser.add_argument("--matched-arrivals", action="store_true")
    parser.add_argument("--serial-check", type=int, default=0)
    parser.add_argument("--trace-offset", type=float, default=0)
    run(parser.parse_args())
