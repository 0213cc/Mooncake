import copy
import importlib.util
import itertools
import json
import unittest
from pathlib import Path

from bandwidth_replay import (
    ARMS,
    LAYERS,
    LAYER_BYTES,
    TIERS,
    balanced_order,
    block_effects,
    check_order,
    check_transport,
    config_check,
    plans,
    compare_window,
)


class BandwidthReplayTest(unittest.TestCase):
    def test_transport_log_rejects_retry_even_if_delivery_succeeds(self):
        check_transport(["retiring it for the new connection"])
        for message in ("Detected error WQE", "Rail paused:", "failover attempt"):
            with self.subTest(message=message), self.assertRaisesRegex(
                ValueError, "Failed routing"
            ):
                check_transport([message, "successful completion"])

    def test_order_counterbalances_restarts(self):
        order = balanced_order()
        check_order(order)
        self.assertEqual(set(map(tuple, order)), set(itertools.permutations(ARMS)))
        for i, block in enumerate(order):
            self.assertEqual(
                list(block).index("direct") < list(block).index("relay"), i % 2 == 0
            )
        for half in (order[:3], order[3:]):
            for position in zip(*half):
                self.assertEqual(set(position), set(ARMS))
        check_order([{"direct": "d01", "relay": "r01"}])
        for invalid in (
            [],
            order[1:],
            order * 2,
            order + [{"direct": "dx", "relay": "rx"}],
        ):
            with self.assertRaises(ValueError):
                check_order(invalid)

    def test_probe_admissions_are_checked_per_layer(self):
        plan = f"Bandwidth GPU read: destination=0, via=2, reads=48, bytes={LAYER_BYTES*48}, target_bytes=1, planned_bytes={LAYER_BYTES}, bias_us=0, limited=0"
        hop = f"GPU read relay: RDMA -> cuda:2 -> NVLink -> cuda:0, bytes={LAYER_BYTES}, direct_suffix=0"
        good = [plan, hop] * LAYERS
        self.assertEqual(plans(good, 0, True), [1] * LAYERS)
        self.assertEqual(plans([], 0, False), [])
        for bad in (
            [plan, plan, hop, hop] + good[4:],
            good[1:],
            good[:-1],
            [plan.replace("limited=0", "limited=1")] + good[1:],
        ):
            with self.assertRaises(ValueError):
                plans(bad, 0, True)
        with self.assertRaises(ValueError):
            plans(good, 1, True)
        with self.assertRaises(ValueError):
            plans(good, 0, False)

    def test_calibration_and_shared_rail_path_checked(self):
        module = (
            Path(__file__).resolve().parents[1]
            / "tent_gpu_relay_policy/bandwidth_config.py"
        )
        spec = importlib.util.spec_from_file_location("bandwidth_config", module)
        cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cfg)
        profile = json.loads(cfg.DEFAULT_PROFILE.read_text())
        for rank in range(2):
            for name in ("direct", "shared", "relay"):
                d = cfg.configuration(
                    "test",
                    rank,
                    relay_enabled=name == "relay",
                    rail_path=None if name == "direct" else "/tmp/run/rails",
                    relay_depth=4,
                    staging_chunks=128,
                )
                config_check(d, rank, name, profile, 4, "/tmp/run/rails")
                d["policy"][0]["gpu_read_relay"]["adaptive"]["max_inflight_slots"] = 32
                with self.assertRaises(ValueError):
                    config_check(d, rank, name, profile, 4, "/tmp/run/rails")

    def test_full_cohort_is_distinct_from_matched_intersection(self):
        rows = [
            dict(
                batch_id=i,
                trace_row=i,
                target=t,
                pages=24,
                input_sha=str(i),
                scheduled_s=i / 6,
                output_sha="abc",
                ttft_ms=20 + i,
                scheduled_ttft_ms=30 + i,
                e2e_ms=40 + i,
            )
            for i, t in enumerate(TIERS * 2)
        ]
        full = {i: (r["target"], [r["ttft_ms"]] * 2, 10.0) for i, r in enumerate(rows)}
        base = rows, full, {}
        trial = copy.deepcopy(base)
        del trial[1][0]
        trial[0][0].update(output_sha="def", ttft_ms=32)
        comparison = compare_window(base, trial)
        self.assertEqual(comparison["all"]["matched_batches"], 5)
        self.assertEqual(comparison["16"]["mean_delta_ms"], 6)
        self.assertEqual(comparison["all"]["output_hash_mismatches"], 1)
        forward = dict(arm="relay", results=comparison)
        reverse = dict(arm="relay", results=compare_window(trial, base))
        estimates = block_effects([forward])["relay"]["16"]
        self.assertIsNone(estimates["paired_block_bootstrap_95_ms"])
        estimates = block_effects([forward, reverse])["relay"]["16"]
        self.assertEqual(estimates["mean_ttft_delta_ms"], 0)
        self.assertEqual(estimates["paired_block_bootstrap_95_ms"], [-6, 6])
        self.assertEqual(estimates["changes"]["ttft_ms_mean"]["faster_blocks"], 1)
        self.assertEqual(
            estimates["changes"]["scheduled_ttft_ms_p95"]["faster_blocks"], 0
        )
        trial[0][1]["scheduled_s"] += 0.01
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            compare_window(base, trial)


if __name__ == "__main__":
    unittest.main()
