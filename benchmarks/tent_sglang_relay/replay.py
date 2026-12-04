import argparse
import hashlib
import http.client
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Lock


@lru_cache(maxsize=8192)
def block(block_id, namespace):
    generator = random.Random(f"tent-sgl-{namespace}:{block_id}")
    return generator.choices(range(1000, 30000), k=512)


def prepare(trace, smoke):
    samples = []
    namespace = "smoke" if smoke else "formal"
    for index, line in enumerate(trace.read_text().splitlines()):
        row = json.loads(line)
        if row["timestamp"] >= 600000 or not 2048 <= row["input_length"] <= 8192:
            continue
        ids = [token for value in row["hash_ids"] for token in block(value, namespace)]
        ids = ids[: row["input_length"]]
        if len(ids) != row["input_length"]:
            raise ValueError(f"Incomplete trace row {index}")
        if smoke:
            ids = ids[:2561]
        length = min(row["output_length"], 16)
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        payload = dict(
            input_ids=ids,
            stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=length, ignore_eos=True),
        )
        samples.append((index, row["timestamp"] / 1000, length, digest, payload))
        if smoke and len(samples) == 4:
            break
    return samples


def generate(port, body, length, due, metadata):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    start = time.monotonic()
    row = dict(metadata, send_ns=time.time_ns(), lag_ms=1000 * (start - due))
    first = None
    last_token = None
    final = {}
    done = False
    try:
        connection.request(
            "POST", "/generate", body, {"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}: {response.read(400)!r}")
        count = 0
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            event = raw[5:].strip()
            if event == b"[DONE]":
                done = True
                break
            frame = json.loads(event)
            if "error" in frame:
                raise ValueError(str(frame["error"]))
            final = frame["meta_info"]
            observed = final.get("completion_tokens", 0)
            if observed > count:
                last_token = time.monotonic()
                if first is None:
                    first = last_token
                    row["first_chunk_tokens"] = observed
                count = observed
        if (
            not done
            or first is None
            or count != length
            or not final.get("finish_reason")
        ):
            raise ValueError(f"Incomplete stream: done={done}, tokens={count}/{length}")
        end = time.monotonic()
        row.update(
            ttft_ms=(first - start) * 1000,
            e2e_ms=(end - start) * 1000,
            tpot_ms=(last_token - first) * 1000 / (count - 1) if count > 1 else None,
            output_tokens=count,
            cached_tokens=final.get("cached_tokens", 0),
            cache=final.get("cached_tokens_details"),
            queue_s=final.get("queue_time"),
            prompt_tokens=final["prompt_tokens"],
            finish=final["finish_reason"],
            output_sha=hashlib.sha256(
                json.dumps(frame.get("output_ids")).encode()
            ).hexdigest(),
        )
    except Exception as error:
        row["error"] = repr(error)
    finally:
        row["end_ns"] = time.time_ns()
        connection.close()
    return row


def run(args):
    samples = prepare(args.trace, args.smoke)
    name = "smoke" if args.smoke else "formal"
    with (args.directory / f"{name}.jsonl").open("x", buffering=1) as output:
        write_lock = Lock()

        def record(ready):
            with write_lock:
                output.write(json.dumps(ready.result()) + "\n")

        for phase_index, phase in enumerate(("seed", "repeat")):
            jobs = []
            for order, (index, offset, length, digest, payload) in enumerate(samples):
                side = (order + phase_index) % 2
                request_id = f"{name}-{phase}-{index}"
                body = json.dumps(
                    dict(payload, rid=request_id), separators=(",", ":")
                ).encode()
                meta = dict(
                    index=index,
                    instance="AB"[side],
                    input_sha=digest,
                    phase=phase,
                    scheduled_s=offset if not args.smoke else 0,
                    rid=request_id,
                )
                jobs.append((args.ports[side], body, length, meta))
            origin = time.monotonic()
            epoch = time.time_ns()
            with ThreadPoolExecutor(max_workers=64) as pool:
                futures = []
                for port, body, length, meta in jobs:
                    due = origin + meta["scheduled_s"]
                    time.sleep(max(0, due - time.monotonic()))
                    future = pool.submit(generate, port, body, length, due, meta)
                    futures.append(future)
                    future.add_done_callback(record)
            rows = [future.result() for future in futures]
            errors = [row for row in rows if "error" in row]
            if errors:
                raise RuntimeError(f"{len(errors)} failed: {errors[0]}")
            if args.smoke:
                time.sleep(2)
            else:
                time.sleep(max(0, origin + 600 - time.monotonic()))
            (args.directory / f"{name}-{phase}.json").write_text(
                json.dumps(
                    dict(start_ns=epoch, end_ns=time.time_ns(), requests=len(rows))
                )
            )
            print(name, phase, len(rows), "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--ports", type=int, nargs=2, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
