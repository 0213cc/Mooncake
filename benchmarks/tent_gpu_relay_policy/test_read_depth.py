import unittest

from bandwidth_run import expand
from read_depth import contrasts, describe, plan


class ReadDepthTest(unittest.TestCase):
    def test_diagnostic_blocks_are_disjoint(self):
        rows = [expand(item) for item in plan()]
        self.assertEqual(len(rows), 68)
        self.assertEqual({s["seed"] for s in rows[:50]}, set(range(83000, 83005)))
        self.assertEqual({s["seed"] for s in rows[50:]}, {83010, 83011})
        self.assertEqual(sum(s["metrics"] for s in rows), 18)
        for s in rows:
            self.assertEqual(s["n"] * s["length"], 18 << 20)
            self.assertEqual((s["seconds"], s["w"], s["chunks"]), (8, 4, 128))
            self.assertEqual(s["arm"] == "direct", s["k"] == 0)

    def test_read_rate_does_not_mix_in_diagnostics(self):
        rows = [expand(item) for item in plan()]
        for r in rows:
            rate = 1000 if r["metrics"] else r["p"]
            r.update(
                gib_s=rate,
                fraction=r["k"] / r["n"],
                slow=rate / 2,
                p99_ms=1 / rate,
                cpu_s_per_gib=7,
            )
            for field in (
                "active_mean",
                "wait_mean",
                "active_us",
                "wait_us",
                "rdma_us",
                "nvlink_us",
                "peak",
            ):
                r["r0_" + field] = 2
                r["r1_" + field] = 4
        stats = list(describe(rows))
        self.assertEqual(len(stats), 10)
        row = next(s for s in stats if (s["k"], s["p"]) == (18, 4))
        self.assertEqual(row["relay_reads_s"], 4096)
        self.assertEqual((row["active_mean"], row["peak"]), (3, 4))
        effects = list(contrasts(rows))
        self.assertEqual(len(effects), 15)
        self.assertTrue(
            all(e["gib_s"]["change_pct"] == (e["p"] - 1) * 100 for e in effects)
        )
        with self.assertRaisesRegex(ValueError, "incomplete cell"):
            list(describe(rows[:-1]))


if __name__ == "__main__":
    unittest.main()
