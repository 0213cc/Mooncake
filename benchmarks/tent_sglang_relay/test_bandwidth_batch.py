import io
import itertools
import json
import time
import unittest
from collections import Counter
from unittest.mock import patch

from bandwidth_arrivals import BATCH_SHAPES, COUNT, DECODE
from bandwidth_batch import deltas, groups, mode, order, profile
from bandwidth_http import calls, check_http, combine, consume, replay
from replay import Stream


def inputs():
    return [
        (
            i,
            DECODE,
            json.dumps(dict(input_ids=[i % 120], stream=True)).encode(),
            dict(prompt=i % 120, index=i, offset_ns=i),
        )
        for i in range(4 * COUNT)
    ]


def frame(index, n, check=True, *, tokens=None, rid=None):
    meta = dict(
        id=rid if rid is not None else f"request-{index}",
        completion_tokens=n,
        prompt_tokens=32,
    )
    if n == DECODE:
        meta["finish_reason"] = dict(type="length")
    event = dict(
        meta_info=meta, output_ids=[100 + index] * n if tokens is None else tokens
    )
    if check:
        event["index"] = index
    return b"data: " + json.dumps(event).encode() + b"\n"


class BatchTest(unittest.TestCase):
    def test_schedule(self):
        blocks = order()
        self.assertEqual(
            set(map(tuple, blocks)), set(itertools.permutations(blocks[0]))
        )
        for start in (0, 3):
            for pos in range(3):
                self.assertEqual(
                    {list(b)[pos] for b in blocks[start : start + 3]}, set(blocks[0])
                )
        self.assertEqual((profile("direct"), mode("fixed")), ("relay", "relay"))
        self.assertEqual(profile("fixed"), "fixed")
        for shape in set(BATCH_SHAPES):
            calls_list = list(calls(inputs(), shape))
            self.assertEqual(len(calls_list), 1440)
            times = []
            rows = []
            for offset, body, labels in calls_list:
                times.extend([offset] * len(labels))
                p = json.loads(body)["input_ids"]
                self.assertEqual(
                    p,
                    [[x["prompt"]] for x in labels]
                    if len(labels) == 2
                    else [labels[0]["prompt"]],
                )
                for row in labels:
                    p = row["index"] % 4
                    row.update(
                        planned_pages=90 if p < 2 else 108,
                        http_inputs=len(labels),
                        send_ns=offset * 1e9,
                        body_sent_ns=offset * 1e9 + 500,
                        lag_ms=0,
                        body_lag_ms=0.01,
                        first_chunk_tokens=1,
                        frame_counts=[[1, 1], [DECODE, DECODE]],
                    )
                    rows.append(row)
            self.assertEqual(times, [i // 2 * 0.25 for i in range(1920)])
            check_http(rows, dict(http_calls=1440))
            parts = dict(groups(rows))
            self.assertEqual(
                [len(parts[k]) for k in ["B", "P", "B90", "P108"]], [960, 960, 480, 480]
            )
            parts["B"][1]["send_ns"] += 8
            with self.assertRaises(ValueError):
                check_http(rows, dict(http_calls=1440))

    def test_separate_stream_clocks(self):
        streams = [Stream(dict(index=i), time.monotonic()) for i in range(2)]
        self.assertFalse(consume(streams, frame(1, 1)))
        self.assertIsNone(streams[0].first)
        first = streams[1].first
        for n in range(1, 9):
            self.assertFalse(consume(streams, frame(0, n)))
        self.assertFalse(consume(streams, frame(1, 8)))
        self.assertTrue(consume(streams, b"data: [DONE]"))
        self.assertEqual(streams[1].first, first)
        self.assertLessEqual(first, streams[0].first)
        self.assertNotEqual(streams[0].row["output_sha"], streams[1].row["output_sha"])
        with self.assertRaises(ValueError):
            consume(streams, frame(1, 8))

    def test_intermediate_list_grows_before_serialization(self):
        stream = Stream({}, time.monotonic())
        result = list(range(DECODE))
        counts = [(1, 1), (2, 2), (3, 3), (4, 5), (5, 6), (7, 8), (8, 8)]
        for n, size in counts:
            consume([stream], frame(0, n, tokens=result[:size]))
            self.assertEqual(stream.output_ids, result[:n])
            self.assertEqual(stream.done, n == DECODE)
        self.assertEqual(stream.row["frame_counts"], [list(x) for x in counts])
        self.assertTrue(consume([stream], b"data: [DONE]"))
        plain = Stream({}, time.monotonic())
        for n in range(1, DECODE + 1):
            consume([plain], frame(0, n, tokens=result[:n]))
        self.assertEqual(stream.row["output_sha"], plain.row["output_sha"])

    def test_every_observed_token_and_stream_id_must_match(self):
        streams = [Stream({}, time.monotonic()) for _ in range(2)]
        consume(streams, frame(0, 1, tokens=[100, 101]))
        self.assertEqual(streams[0].row["first_chunk_tokens"], 1)
        for event in (
            frame(0, 2, tokens=[100, 102]),
            frame(0, 3, tokens=[100, 101]),
            frame(0, 2, tokens=[100, 101], rid="other"),
            frame(1, 1, rid="request-0"),
            frame(0, 8, tokens=[100, 102] + [1] * 6),
            frame(0, 8, tokens=[100, 101] + [1] * 7),
        ):
            with self.assertRaises(ValueError):
                consume(streams, event)

    def test_cumulative_count_validation(self):
        rows = [
            dict(
                first_chunk_tokens=1,
                frame_counts=[[1, 1], [3, 4], [DECODE, DECODE]],
                spacing="P",
                http_inputs=1,
            )
            for _ in range(2)
        ]
        clock = dict(http_calls=3 * COUNT)
        check_http(rows, clock)
        for bad in ([3, 2], [0, 1], [7, 9], [8, 8]):
            rows[0]["frame_counts"][1] = bad
            with self.assertRaises(ValueError):
                check_http(rows, clock)

    def test_invalid_and_single(self):
        stream = Stream({}, time.monotonic())
        for line in (b"data: [DONE]", frame(2, 1), b'data: {"error": "invalid"}'):
            with self.assertRaises(ValueError):
                consume([stream], line)
        consume([stream], frame(0, 1, False))
        consume([stream], frame(0, 8, False))
        self.assertTrue(consume([stream], b"data: [DONE]"))
        self.assertEqual(stream.row["first_chunk_tokens"], 1)
        with self.assertRaises(ValueError):
            combine(
                b'{"input_ids":[4],"stream":true}', b'{"input_ids":[5],"stream":false}'
            )

    def test_block_interaction(self):
        arms = {}
        b = order()[0]
        for name in b:
            times = {"direct": (84, 100), "relay": (86, 90), "fixed": (88, 89)}[name]
            arms[b[name]] = dict(
                summary={
                    k: dict(ttft_ms={"mean": x})
                    for k, x in zip("PB", times, strict=True)
                }
            )
        effect = deltas([b], arms, "direct", "relay")
        self.assertEqual(effect["interaction"]["deltas_ms"], [-12])


class ClientTest(unittest.IsolatedAsyncioTestCase):
    async def test_local_sse(self):
        from aiohttp import web

        async def handle(request):
            ids = (await request.json())["input_ids"]
            width = 2 if isinstance(ids[0], list) else 1
            data = b"".join(
                frame(i, n, width == 2)
                for n in range(1, 9)
                for i in reversed(range(width))
            )
            return web.Response(
                body=data + b"data: [DONE]\n", content_type="text/event-stream"
            )

        app = web.Application()
        app.router.add_post("/generate", handle)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = runner.addresses[0][1]
            small = list(calls(inputs(), "BPPB"))
            jobs = [
                (0, b, items)
                for t, b, items in (
                    small[0],
                    small[240],
                    small[241],
                    small[242],
                    small[243],
                    small[-1],
                )
            ]
            output = io.StringIO()
            with patch("bandwidth_http.COUNT", 2), patch(
                "bandwidth_http.schedule", return_value=[]
            ), patch("bandwidth_http.calls", return_value=jobs):
                clock = await replay(port, {}, "BPPB", output)
            rows = list(map(json.loads, output.getvalue().splitlines()))
            self.assertEqual(clock["requests"], 8)
            self.assertEqual(Counter(x["http_inputs"] for x in rows), {1: 4, 2: 4})
            self.assertTrue(
                all(
                    x["body_sent_ns"] >= x["send_ns"] and x["output_tokens"] == 8
                    for x in rows
                )
            )
        finally:
            await runner.cleanup()
