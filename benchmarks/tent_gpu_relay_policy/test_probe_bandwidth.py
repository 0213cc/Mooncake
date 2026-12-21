import unittest

from bandwidth_run import expand
from probe_bandwidth import (
    MIB,
    SHAPES,
    blocks,
    choose_granularity,
    choose_ranks,
    plans,
    stats,
    verified,
)

LINE = dict(share=0.375, offset_bytes=0)
PROFILE = dict(version=2, split_alignment=65536, isolated=LINE, pipelined=LINE)


class ProbeTest(unittest.TestCase):
    def test_group_by_actual_granularity(self):
        screen = plans("granularity", 1, PROFILE)
        self.assertEqual(len(screen), 288)
        rows = []
        for plan in screen:
            p = expand(plan)
            self.assertEqual(p["n"] * p["length"], 18 * MIB)
            if "eighths" in p:
                step = p["eighths"]
                if p["n"] == 1:
                    self.assertEqual(p["relay_bytes"], 18 * MIB * step // 8)
                if p["n"] == 18 and step == 2:
                    self.assertEqual(p["k"], 4)
                target = 2 if p["n"] == 1 else 4
                rows.append(
                    dict(w=p["w"], n=p["n"], point=step, gib_s=80 - abs(step - target))
                )
        choices = choose_granularity(rows)
        self.assertEqual(len(choices), 8)
        self.assertTrue(all(c["eighths"]["common"] == 3 for c in choices))
        self.assertTrue(all(c["eighths"]["default_size"] == 4 for c in choices))
        held = plans("grancheck", 1, PROFILE, choices)
        self.assertEqual(len(held), 5 * 2 * (6 + 5 * (len(SHAPES) - 1)))
        self.assertFalse({p["seed"] for p in held} & {p["seed"] for p in screen})
        with self.assertRaisesRegex(ValueError, "plan mismatch"):
            verified([dict(name="0000", spec=expand(held[0]))], screen)

    def test_rank_order_and_equal_sum(self):
        screen = plans("asymmetric", 16, PROFILE)
        self.assertEqual(len(screen), 150)
        rows = []
        for plan in screen:
            p = expand(plan)
            a, b = p["ks"]
            rate = {(12, 24): 120, (24, 12): 30, (0, 24): 62, (24, 0): 62}.get(
                (a, b), 40
            )
            rows.append(dict(seed=p["seed"], w=p["w"], point=f"{a}/{b}", gib_s=rate))
        choices = choose_ranks(rows, [dict(p=16, w=w, n=48, k=18) for w in (1, 4)], 16)
        for entry in choices:
            self.assertEqual(
                entry["pairs"], dict(coarse=[0, 24], offset1=[17, 19], offset6=[12, 24])
            )
        held = plans("rankcheck", 16, PROFILE, choices)
        for w in (1, 4):
            pts = [p for p in held if p["w"] == w and p["seed"] == 80440 and "ks" in p]
            self.assertEqual(len(pts), 8)
            self.assertIn([12, 12], [p["ks"] for p in pts])
            self.assertIn([18, 18], [p["ks"] for p in pts])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(blocks(rows))

    def test_paired_orientations_use_the_same_seed(self):
        rows = []
        for seed in range(5):
            for name, value in (("0/24", 12), ("24/0", 3), ("12/12", 5)):
                rows.append(
                    dict(
                        seed=seed,
                        point=name,
                        gib_s=value * (seed + 1),
                        slow=value / 2,
                        p99_ms=12 / value,
                    )
                )
        info = stats(rows, [0, 24], "12/12")
        self.assertAlmostEqual(info["gib_s"]["change_pct"], 20)
        self.assertAlmostEqual(info["slow"]["hi_pct"], 20)
        self.assertAlmostEqual(info["p99_ms"]["change_pct"], 100 * (5 / 6 - 1))


if __name__ == "__main__":
    unittest.main()
