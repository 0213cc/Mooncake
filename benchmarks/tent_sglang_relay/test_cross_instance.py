import asyncio
import io
import json
import time
import unittest
from importlib.util import find_spec

from analyze import schedule, summarize_requests
from audit_routes import admissions_by_layer
from capacity import overlap, queue_intervals
from engine_config import configuration
from replay import Stream, arrivals, outcome, run_async


class CrossInstanceTest(unittest.TestCase):
    def test_four_rail_fallback_uses_direct_devices(self):
        for rank in (0, 1):
            native = configuration("host", "B", rank, "four-direct", 0)
            self.assertEqual(
                native["topology"]["rdma_whitelist"],
                [f"mlx5_{index}" for index in (4, 5, 6, 7)],
            )
            self.assertNotIn("policy", native)
            for percent in (0, 25, 50, 100):
                split = configuration("host", "B", rank, "four-split", percent)
                self.assertEqual(split["topology"], native["topology"])
                selected = split["policy"]
                self.assertEqual(
                    selected[-1],
                    dict(
                        name="memory_default",
                        segment_type="memory",
                        devices=["mlx5_6", "mlx5_7"],
                    ),
                )
                if percent:
                    self.assertEqual(selected[0]["devices"], selected[-1]["devices"])
                    self.assertEqual(
                        selected[0]["gpu_read_relay"],
                        dict(
                            via=rank + 2, destination=rank, ingress_nic=f"mlx5_{rank+4}"
                        ),
                    )
                    self.assertEqual(selected[0]["remote_read_percent"], percent)
                else:
                    self.assertEqual(len(selected), 1)

    def test_four_adaptive_policy_uses_eft_parameters(self):
        for rank in (0, 1):
            config = configuration("host", "B", rank, "four-adaptive", 0)
            self.assertEqual(
                config["topology"]["rdma_whitelist"],
                ["mlx5_4", "mlx5_5", "mlx5_6", "mlx5_7"],
            )
            selected = config["policy"]
            self.assertNotIn("remote_read_percent", selected[0])
            self.assertTrue(all("devices" not in policy for policy in selected))
            self.assertEqual(
                selected[0]["gpu_read_relay"]["ingress_nic"], f"mlx5_{rank+4}"
            )
            self.assertNotIn(
                "policy", configuration("host", "A", rank, "four-adaptive", 0)
            )
            with self.assertRaises(ValueError):
                configuration("host", "B", rank, "four-adaptive", 25)
            adaptive = selected[0]["gpu_read_relay"]["adaptive"]
            self.assertTrue(adaptive["enabled"])
            self.assertEqual(adaptive["margin_us"], 700)
            self.assertGreater(adaptive["direct_bandwidth_bytes_per_sec"], 0)
            self.assertGreater(adaptive["relay_bandwidth_bytes_per_sec"], 0)
            self.assertEqual(adaptive["relay_bandwidth_bytes_per_sec"], 12 << 30)
            self.assertGreater(adaptive["max_inflight_bytes"], 0)
            self.assertGreater(adaptive["max_inflight_slots"], 0)

    def test_adaptive_calibration_margin(self):
        config = configuration("host", "B", 0, "four-adaptive", 0, margin_us=540)
        relay = config["policy"][0]["gpu_read_relay"]
        self.assertEqual(relay["adaptive"]["margin_us"], 540)
        faster = configuration(
            "host", "B", 0, "four-adaptive", 0, relay_bandwidth_gibs=16
        )
        self.assertEqual(
            faster["policy"][0]["gpu_read_relay"]["adaptive"][
                "relay_bandwidth_bytes_per_sec"
            ],
            16 << 30,
        )
        with self.assertRaises(ValueError):
            configuration("host", "B", 0, "four-adaptive", 0, margin_us=-1)
        for invalid in (0, 1e-12, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                configuration(
                    "host", "B", 0, "four-adaptive", 0, relay_bandwidth_gibs=invalid
                )

    def test_remote_read_queue_overlap(self):
        rows = [
            dict(
                forward_entry_s=end,
                queue_s=duration,
                retractions=0,
                send_ns=0,
                end_ns=10**10,
            )
            for end, duration in [(3, 2), (4, 1.5), (7, 1)]
        ]
        intervals = queue_intervals(rows)
        self.assertEqual(intervals, [(10**9, 4 * 10**9), (6 * 10**9, 7 * 10**9)])
        counts = overlap(
            [(10, 40), (60, 70)],
            [(0, 11, 1, 0), (12, 30, 2, 0), (35, 61, 4, 0), (71, 80, 8, 3)],
        )
        self.assertEqual(
            (
                counts["fully_overlapping_bytes"],
                counts["bytes_completing_while_queued"],
                counts["possibly_overlapping_bytes"],
                counts["remote_bytes"],
            ),
            (2, 7, 7, 15),
        )
        self.assertEqual(counts["unknown_bytes"], 3)
        self.assertEqual(counts["calls_overlapping_queue"], 3)
        self.assertEqual(counts["calls_completing_while_queued"], 3)
        spanning = overlap([(10, 40)], [(0, 50, 8, 0), (20, 30, 0, 0)])
        self.assertEqual(spanning["calls_overlapping_queue"], 1)
        self.assertEqual(spanning["calls_completing_while_queued"], 0)

    def test_stream_hashes_all_token_ids(self):
        for chunks in (([10], [10, 11]), ([10], [11])):
            stream = Stream({}, time.monotonic())
            for count, ids in enumerate(chunks, start=1):
                stream.consume(
                    b"data: "
                    + json.dumps(
                        dict(output_ids=ids, meta_info={"completion_tokens": count})
                    ).encode()
                )
            self.assertEqual(stream.output_ids, [10, 11])

    def test_diagnostic_layer_boundaries(self):
        events = [(1, "local"), (2, "remote"), (3, None), (4, "remote"), (5, None)]
        self.assertEqual(admissions_by_layer(events, 2), (1, 1))
        with self.assertRaises(ValueError):
            admissions_by_layer(events + [(6, "local")], 2)

    def test_physical_routes(self):
        visible = [2, 3, 0, 1]
        for rank in (0, 1):
            seed = configuration("host", "A", rank, "relay", 25)
            self.assertEqual(len(seed["policy"]), 1)
            single = configuration("host", "B", rank, "single", 25)
            dual = configuration("host", "B", rank, "dual", 25)
            relay = configuration("host", "B", rank, "relay", 25)
            self.assertEqual(single["policy"], [relay["policy"][-1]])
            alternate = relay["policy"][0].copy()
            hop = alternate.pop("gpu_read_relay")
            self.assertEqual(
                (visible[hop["via"]], visible[hop["destination"]]), (rank, rank + 2)
            )
            self.assertEqual(alternate, dual["policy"][0])
            self.assertFalse(alternate["same_machine"])
            self.assertEqual(alternate["remote_read_percent"], 25)
            self.assertEqual(alternate["min_size"], 512 << 10)
            self.assertNotEqual(alternate["devices"], single["policy"][0]["devices"])

    def test_manual_share_keeps_native_direct_selection(self):
        visible = (2, 3, 0, 1)
        for rank in (0, 1):
            baseline = configuration("host", "B", rank, "native", 0)
            self.assertNotIn("policy", baseline)
            self.assertEqual(
                baseline["topology"]["rdma_whitelist"], ["mlx5_6", "mlx5_4"]
            )
            single = configuration("host", "B", rank, "native-single", 0)
            self.assertEqual(
                single, dict(baseline, topology={"rdma_whitelist": ["mlx5_6"]})
            )
            self.assertEqual(configuration("host", "B", rank, "manual", 0), baseline)
            for share in (25, 100):
                manual = configuration("host", "B", rank, "manual", share)
                selected, fallback = manual.pop("policy")
                self.assertEqual(manual, baseline)
                self.assertEqual(
                    fallback, {"name": "memory_default", "segment_type": "memory"}
                )
                self.assertFalse(selected["same_machine"])
                self.assertEqual(selected["remote_read_percent"], share)
                self.assertNotIn("devices", selected)
                self.assertNotIn("transports", selected)
                hop = selected["gpu_read_relay"]
                self.assertEqual(hop["ingress_nic"], "mlx5_4")
                self.assertEqual(
                    (visible[hop["via"]], visible[hop["destination"]]), (rank, rank + 2)
                )
                self.assertEqual(
                    configuration("host", "A", rank, "manual", share),
                    configuration("host", "A", rank, "native", 0),
                )

    def test_arrivals_reuse_seeded_inputs_and_preserve_bursts(self):
        samples = [
            (index, offset, 16, str(index), {})
            for index, offset in enumerate([0, 0, 300, 450])
        ]
        seed = list(arrivals(samples, "seed", 600, 1))
        self.assertEqual([item[2] for item in seed], [0, 0, 300, 450])
        repeats = list(arrivals(samples, "repeat", 2.1, 4))
        self.assertEqual(
            [item[2] for item in repeats], [0, 0, 0.5, 0.75, 1, 1, 1.5, 1.75, 2, 2]
        )
        shifted = list(arrivals(samples, "repeat", 1, 4, 300))
        self.assertEqual([item[1] for item in shifted], [2, 3, 0, 1])

    def test_duplicate_arrival_is_rejected(self):
        row = dict(index=1, cycle=0, input_sha="prompt", scheduled_s=0.0)
        with self.assertRaises(ValueError):
            schedule([row, row])

    def test_timeout_counts_against_throughput_and_ttft_attainment(self):
        window = dict(
            requests=2,
            errors=1,
            instance="B",
            start_ns=0,
            end_ns=5_000_000_000,
            offered_s=1,
            client="aiohttp",
        )
        complete = dict(
            instance="B",
            index=0,
            scheduled_s=0,
            input_sha="prompt",
            output_sha="tokens",
            end_ns=2_000_000_000,
            body_sent_ns=2000,
            body_lag_ms=0.002,
            lag_ms=0,
            ttft_ms=1000,
            e2e_ms=2000,
            tpot_ms=None,
            prompt_tokens=32,
            output_tokens=1,
            queue_s=0,
            cache=None,
        )
        expired = dict(instance="B", error="TimeoutError()")
        result = summarize_requests([complete, expired], window)
        self.assertEqual(result["ttft_ms"]["p95"], 1000)
        self.assertEqual(result["completed_ttft_within_2s"], 1)
        self.assertEqual(result["timeout_requests"], 1)
        self.assertEqual(result["timeouts_before_first_token"], 1)
        self.assertEqual(result["dispatched_in_window"], 1)
        self.assertEqual(result["completed_rps"], 0.2)

    def test_terminal_empty_stream_is_distinct_from_truncated_generation(self):
        self.assertEqual(
            outcome(
                {"error": "ValueError('Incomplete stream: done=True, tokens=0/14')"}
            ),
            "empty_stream",
        )
        self.assertEqual(
            outcome(
                {"error": "ValueError('Incomplete stream: done=True, tokens=2/14')"}
            ),
            "partial_stream",
        )

    @unittest.skipUnless(find_spec("aiohttp"), "open-loop HTTP client needs aiohttp")
    def test_async_client_records_body_dispatch_and_complete_stream(self):
        async def mock_server(reader, writer):
            headers = await reader.readuntil(b"\r\n\r\n")
            self.assertIn(b"POST /generate", headers)
            body = b'data: {"meta_info":{"completion_tokens":1,"cached_tokens":0,"queue_time":0.2,"prompt_tokens":8,"finish_reason":{"type":"length"}},"output_ids":[9]}\n\ndata: [DONE]\n\n'
            writer.write(
                f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            await writer.drain()
            writer.close()

        async def exercise():
            server = await asyncio.start_server(mock_server, "127.0.0.1", 0)
            output = io.StringIO()
            async with server:
                port = server.sockets[0].getsockname()[1]
                rows = await run_async(
                    port, [(0, 1, b"{}", {})], time.monotonic(), output
                )
            self.assertEqual(rows, [json.loads(output.getvalue())])
            self.assertEqual(rows[0]["queue_s"], 0.2)
            self.assertLessEqual(rows[0]["body_sent_ns"], rows[0]["end_ns"])

        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
