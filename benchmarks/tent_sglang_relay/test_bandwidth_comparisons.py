import unittest

from bandwidth_comparisons import contrast, rate_contrast


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.order = [{"direct": f"d{i}", "relay": f"r{i}"} for i in range(6)]
        self.summary = {
            "pooled": {
                arm: {
                    "P": dict(
                        requests=12,
                        remote_bytes=12 << 20,
                        queue_ms={"mean": queue},
                        ttft_ms=dict(mean=duration, p95=200, p99=250),
                        e2e_ms=dict(mean=duration + 30),
                    )
                }
                for arm, queue, duration in (("direct", 15, 105), ("relay", 12, 100))
            },
            "arms": {name: {} for b in self.order for name in b.values()},
            "deltas": {
                "relay_vs_direct": {"P": {"deltas_ms": [-5] * 6, "ci95_ms": [-6, -4]}}
            },
        }
        self.table = {
            ("direct", "relay", "P", name): dict(
                mean_delta=delta, **{f"block_{j+1}": delta for j in range(6)}
            )
            for name, delta in [
                ("mean_ms", -5),
                ("queue_ms", -3),
                ("outside_queue_ms", -2),
            ]
        }

    def evaluate(self):
        return contrast(self.summary, self.order, "direct", "relay", "P", self.table)

    def test_bytes_and_queue_are_per_request(self):
        result = self.evaluate()
        self.assertEqual(result["base_remote_mib"], 1)
        self.assertEqual(result["faster_blocks"], 6)
        self.assertEqual(result["outside_queue_delta_ms"], -2)
        self.assertEqual(result["e2e_delta_ms"], -5)
        self.assertAlmostEqual(result["ttft_change_pct"], -500 / 105)

    def test_paired_rates_and_missing_cohort(self):
        rates = {}
        for i, block in enumerate(self.order):
            rates[block["direct"], "P"] = 10 if i < 3 else 20
            rates[block["relay"], "P"] = 20

        def compare():
            return rate_contrast(rates, self.order, "direct", "relay", "P")

        result = compare()
        self.assertEqual(result["active_blocks"], 6)
        self.assertEqual(result["base_active_gib_s"], 15)
        self.assertEqual(result["active_change_pct"], 50)
        self.assertLessEqual(result["active_low_pct"], 50)
        self.assertGreaterEqual(result["active_high_pct"], 50)
        rates["r2", "P"] = 0
        with self.assertRaisesRegex(ValueError, "Invalid Store"):
            compare()
        del rates["r2", "P"]
        self.assertEqual(compare()["active_blocks"], 5)
        self.assertIsNone(compare()["active_change_pct"])

    def test_disagreeing_restart_even_with_same_mean(self):
        self.summary["deltas"]["relay_vs_direct"]["P"]["deltas_ms"][:2] = [-4, -6]
        with self.assertRaisesRegex(ValueError, "Restart mismatch"):
            self.evaluate()

    def test_unequal_sample_sizes(self):
        self.summary["pooled"]["relay"]["P"]["requests"] -= 1
        with self.assertRaisesRegex(ValueError, "Unequal request"):
            self.evaluate()

    def test_queue_only_explanation_not_assumed(self):
        self.table[("direct", "relay", "P", "queue_ms")]["mean_delta"] = -5
        with self.assertRaisesRegex(ValueError, "queue_ms"):
            self.evaluate()
