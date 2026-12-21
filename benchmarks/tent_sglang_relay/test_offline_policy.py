import hashlib
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from adaptive_preflight import expected_config, verify_queue_probe
from engine_config import MAX_PROFILE_PAGES, configuration, profile_settings
from offline_policy import (
    LAYER_BYTES,
    Model,
    Trace,
    choose,
    limit,
    pipeline,
    queue_profile,
    simulate,
    tail_change,
    waits,
    workload,
)


class OfflinePolicyTest(unittest.TestCase):
    def test_preflight_requires_frozen_profile_and_exercises_48_pages(self):
        model = Model(100, 20, 10, 4, 15, 24, 100, 0, 0)
        for count in (25, 0, 32):
            raw = json.dumps(
                queue_profile(model, [dict(pages=48, relay=count)])
            ).encode()
            with patch("pathlib.Path.read_bytes", return_value=raw), patch.dict(
                os.environ,
                RELAY_QUEUE_PROFILE="frozen.json",
                RELAY_QUEUE_PROFILE_SHA256=hashlib.sha256(raw).hexdigest(),
            ):
                if count == 25:
                    for name in ("offline", "queue"):
                        config = expected_config(name, 0, "host")
                        adaptive = config["policy"][0]["gpu_read_relay"]["adaptive"]
                        self.assertEqual(
                            adaptive["queue_profile"]["adjust"], name == "queue"
                        )
                else:
                    with self.assertRaisesRegex(ValueError, "48-page"):
                        expected_config("queue", 0, "host")
                os.environ["RELAY_QUEUE_PROFILE_SHA256"] = "wrong"
                with self.assertRaisesRegex(ValueError, "frozen"):
                    expected_config("queue", 0, "host")

    def test_preflight_matches_the_plan_of_each_layer(self):
        profile = dict(initial_reads=[0] * 48 + [25], adjust=True)

        def layer(planned, actual):
            return [
                f"Queue GPU read: destination=0, reads=48, bytes={48 * LAYER_BYTES}, base=25, planned={planned}, requested={planned}",
                *["GPU read relay: RDMA -> cuda:2 -> NVLink -> cuda:0, bytes=589824"]
                * actual,
            ]

        fixed = layer(25, 25) * 27
        changed = layer(25, 25) + layer(27, 27) * 26
        self.assertEqual(verify_queue_probe(changed, 0, profile), 25 + 26 * 27)
        self.assertEqual(
            verify_queue_probe(fixed, 0, dict(profile, adjust=False)), 25 * 27
        )
        with self.assertRaises(ValueError):
            verify_queue_probe(changed, 0, dict(profile, adjust=False))
        for wrong in (
            fixed[:-1],
            layer(26, 26) * 27,
            layer(25, 24) + layer(25, 26) + layer(25, 25) * 25,
        ):
            with self.assertRaises(ValueError):
                verify_queue_probe(wrong, 0, profile)

    def test_extrapolation_only_increases_remote_reads(self):
        model = Model(100, 20, 10, 4, 15, 24, 100, 0, 0)
        trace = Trace(np.array([4]), np.array([[11, 22]]), np.array([[1, 2]]))
        data = SimpleNamespace(
            pages=np.array([48]), minute=np.array([0]), traces={"direct4": trace}
        )
        extended = workload(data, model, 108)
        np.testing.assert_array_equal(extended.local, trace.local)
        np.testing.assert_array_equal(extended.idle_ms, trace.idle_ms)
        np.testing.assert_allclose(extended.service_ms, [[23, 46]])

    def test_export_through_capacity_and_freeze_offline_gate(self):
        model = Model(100, 20, 10, 4, 15, 24, 100, 0, 0)
        profile = queue_profile(
            model,
            [
                dict(pages=15, relay=1),
                dict(pages=42, relay=21),
                dict(pages=56, relay=30),
                dict(pages=128, relay=32),
                dict(pages=129, relay=32),
            ],
        )
        self.assertEqual(len(profile["initial_reads"]), 129)
        self.assertEqual(profile["initial_reads"][42], 21)
        self.assertEqual(profile["initial_reads"][56], 30)
        self.assertEqual(profile["initial_reads"][128], 32)
        self.assertEqual(sum(profile["initial_reads"]), 83)
        self.assertEqual(profile["relay_us"], 24)
        for rank in (0, 1):
            configs = [
                configuration("host", "B", rank, arm, 0, queue_profile=profile)
                for arm in ("four-offline", "four-queue")
            ]
            for config, adjust in zip(configs, (False, True), strict=True):
                relay = config["policy"][0]["gpu_read_relay"]
                self.assertEqual(relay["ingress_nic"], f"mlx5_{4 + rank}")
                settings = relay["adaptive"]
                self.assertNotIn("margin_us", settings)
                self.assertEqual(settings["queue_profile"].pop("adjust"), adjust)
                self.assertEqual(settings["queue_profile"], profile)
            self.assertEqual(*configs)

    def test_frozen_profile_covers_pilot_and_merged_batches(self):
        bench = Path(__file__).resolve().parent
        frozen = bench.parents[1] / "policy/queue-profile.json"
        profile = json.loads(frozen.read_text())
        settings = profile_settings(profile, adjust=True)
        counts = settings["queue_profile"]["initial_reads"]
        summary = json.loads(
            (bench / "results/e2e-capacity-2026-12-15/summary.json").read_text()
        )
        observed = {
            int(pages)
            for window in summary.values()
            for pages in window["layer_calls_by_pages"]
        }
        self.assertEqual(
            {size: counts[size] for size in observed},
            {42: 22, 48: 25, 60: 32, 90: 32, 108: 32},
        )
        self.assertEqual(counts[:41], [0] * 41)
        self.assertEqual(counts[41], 21)
        self.assertTrue(all(counts[41:]))
        self.assertEqual(counts[57], 31)
        self.assertEqual(counts[58:], [32] * (MAX_PROFILE_PAGES - 57))

    def test_profile_rejects_conflicting_or_invalid_configuration(self):
        model = Model(100, 20, 10, 4, 15, 5, 100, 0, 0)
        profile = queue_profile(model, [dict(pages=48, relay=25)])
        for bad in (
            None,
            {},
            dict(profile, version=2),
            dict(profile, page_bytes=1),
            dict(profile, relay_us=float("nan")),
            dict(profile, shared_us=20),
            dict(profile, initial_reads=profile["initial_reads"][:49]),
            dict(profile, initial_reads=profile["initial_reads"] + [0]),
            dict(profile, initial_reads=[0] * MAX_PROFILE_PAGES + [33]),
            dict(profile, initial_reads=[0] * MAX_PROFILE_PAGES + [True]),
        ):
            with self.assertRaises(ValueError):
                configuration("host", "B", 0, "four-queue", 0, queue_profile=bad)
        for arm, percent in (("four-offline", 50), ("four-direct", 0)):
            with self.assertRaises(ValueError):
                configuration("host", "B", 0, arm, percent, queue_profile=profile)
        with self.assertRaises(ValueError):
            configuration(
                "host", "B", 0, "four-queue", 0, margin_us=3, queue_profile=profile
            )

    def test_pipeline_hides_only_cross_read_work(self):
        self.assertEqual(pipeline(0, 10, 5, 100), 0)
        self.assertEqual(pipeline(1, 10, 5, 100), 115)
        self.assertEqual(pipeline(20, 10, 5, 100), 305)
        self.assertEqual(pipeline(20, 10, 15, 100), 410)

    def test_worker_reuse_waits_for_delivery(self):
        self.assertEqual(pipeline(10, 10, 5, 100, workers=1), 250)
        self.assertEqual(pipeline(10, 10, 0, 100, workers=1), 200)

    def test_budget_counts_whole_reads(self):
        self.assertEqual(limit(1), 0)
        self.assertEqual(limit(16), 15)
        self.assertEqual(limit(48), 32)
        self.assertEqual(limit(42, slots=9), 9)
        self.assertEqual(limit(42, capacity=3 * LAYER_BYTES - 1), 2)
        self.assertEqual(limit(8, slots=0), 0)

    def test_rank_barrier_and_batch_wait(self):
        trace = Trace(np.array([0]), np.array([[20, 18]]), np.array([[1, 4]]))
        np.testing.assert_equal(trace.finish(), [22])
        np.testing.assert_equal(waits(trace.finish(), 15), [7])
        model = Model(100, 20, 10, 5, 15, 5, 100, 0, 0)
        direct = simulate(trace, model, 32, 0, 0)
        self.assertEqual(direct["gain_ms"], 0)
        early = simulate(trace, model, 32, 20, 0)
        self.assertEqual(simulate(trace, model, 32, 20, 25)["gain_ms"], 0)
        self.assertAlmostEqual(
            early["ingress_ms"] - early["exposed_ms"], early["gain_ms"]
        )
        self.assertGreater(early["exposed_ms"], 0)
        self.assertEqual(simulate(trace, model, 32, 16, 0)["exposed_ms"], 0)
        with self.assertRaisesRegex(ValueError, "Infeasible"):
            simulate(trace, model, 48, 33, 0)

    def test_gate_requires_strict_margin_and_protects_batch_p95(self):
        direct = dict(relay=0, gain_ms=0, p95_delta_ms=0)
        smaller = dict(relay=10, gain_ms=4, p95_delta_ms=0)
        larger = dict(relay=11, gain_ms=4, p95_delta_ms=-1)
        change = tail_change(np.array([10, 10]), np.array([11, 11]))
        self.assertEqual(change, 1)
        unsafe = dict(relay=12, gain_ms=5, p95_delta_ms=change)
        plans = [direct, larger, smaller, unsafe]
        self.assertEqual(choose(plans, 4), direct)
        self.assertEqual(choose(plans, 3), smaller)


if __name__ == "__main__":
    unittest.main()
