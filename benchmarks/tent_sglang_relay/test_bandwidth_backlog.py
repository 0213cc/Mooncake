import unittest
from bandwidth_backlog import analyze_window


class BacklogTest(unittest.TestCase):
    def test_queue_growth_includes_zero_steps(self):
        rows = [
            dict(
                forward_entry_s=t,
                offset_ns=i * 100_000_000,
                send_ns=i * 100_000_000,
                queue_ms=q,
                ttft_ms=q + 10,
            )
            for i, (t, q) in enumerate(((1.10, 100), (1.10, 0), (1.35, 150)))
        ]
        v = analyze_window(rows, 10)
        self.assertEqual(v["requests"], 3)
        self.assertEqual(v["joint_steps"], 1)
        self.assertAlmostEqual(v["distinct_ms"], 250)
        self.assertAlmostEqual(v["per_request_ms"], 125)
        self.assertAlmostEqual(v["growth_ms"], 50)
        self.assertAlmostEqual(v["entry_residual_ms"], 0)
        with self.assertRaises(ValueError):
            analyze_window(rows, 12)


if __name__ == "__main__":
    unittest.main()
