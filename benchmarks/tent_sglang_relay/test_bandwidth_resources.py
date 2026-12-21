import unittest

from bandwidth_resources import GIB, MIB, summarize


class ResourceTest(unittest.TestCase):
    def test_window_and_units(self):
        rows = [
            dict(
                utc_ns=i,
                cgroup_bytes=(200 + i) * GIB,
                limit_bytes=251 * GIB,
                rss_bytes=(120000 + i) * MIB,
                **{f"mlx5_{n}_qp": i * 7 for n in range(4, 8)},
                **{f"mlx5_{n}_mr": i * 2 for n in range(4, 8)},
            )
            for i in range(20)
        ]
        report = summarize(rows, 4, 9)
        self.assertEqual(report["samples"], 6)
        self.assertEqual(report["min_free_gib"], 42)
        self.assertEqual(report["rss_mib"], 120006.5)
        self.assertEqual(report["qps"], 182)
        self.assertEqual(report["mrs"], 52)
        self.assertEqual(report["qp_span"], 140)
        self.assertEqual(report["mr_span"], 40)
        with self.assertRaises(ValueError):
            summarize(rows, 5, 7)
