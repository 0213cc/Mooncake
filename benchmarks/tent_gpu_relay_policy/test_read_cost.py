import unittest

from bandwidth_run import expand
from read_cost import TOTAL, adjusted, comparisons, fit, interpolate, make_plan

PROFILE = dict(
    version=2,
    split_alignment=65536,
    isolated=dict(share=0.5, offset_bytes=1835008),
    pipelined=dict(share=23 / 64, offset_bytes=0),
)


class ReadCostTest(unittest.TestCase):
    def test_preserves_reference_and_validates(self):
        self.assertEqual(adjusted(PROFILE, 576, 64), PROFILE)
        self.assertEqual(adjusted(PROFILE, 256, 0), PROFILE)
        scaled = adjusted(PROFILE, 256, 32)
        self.assertEqual(scaled["isolated"]["share"], 0.5 / 1.625)
        self.assertEqual(scaled["isolated"]["offset_bytes"], round(1835008 / 1.625))
        self.assertEqual(PROFILE["isolated"]["offset_bytes"], 1835008)
        for kib, step in [(128, 1), (1024, -1), (2048, 32), (768, 65)]:
            with self.assertRaises(ValueError):
                adjusted(PROFILE, kib, step)

    def test_grid_interpolates_discrete_read_counts(self):
        grid = list(range(9))
        self.assertEqual(interpolate(18, grid, 0), 0)
        self.assertEqual(interpolate(18, grid, 4), 2)
        self.assertAlmostEqual(interpolate(18, grid, 6), 2 + 2 / 3)
        self.assertEqual(interpolate(18, grid, 18), 8)
        with self.assertRaises(ValueError):
            interpolate(18, grid, 19)

    def test_fit_excludes_other_sizes_and_breaks_ties(self):
        screen = [
            dict(w=w, n=n, grid_gib_s=[100] * 9) for w in (1, 4) for n in (18, 72)
        ]
        screen.append(dict(w=4, n=24, grid_gib_s=[]))
        self.assertEqual(fit(screen, PROFILE)["step"], 0)
        for cell in screen[:-1]:
            peak = 2 if cell["n"] == 72 else 4
            cell["grid_gib_s"] = [100 - abs(i - peak) for i in range(9)]
        result = fit(screen, PROFILE)
        self.assertGreater(result["step"], 0)
        self.assertEqual(len(result["candidates"]), 65)

    def test_unseen_lengths_and_block_statistics(self):
        plan = make_plan(PROFILE, 1, 0.375, 24)
        self.assertEqual(len(plan), 160)
        rows = []
        for spec in plan:
            s = expand(spec)
            self.assertEqual(s["length"] * s["n"], TOTAL)
            point = "adjusted" if "cost_step" in s else s["arm"]
            gain = {24: 2, 48: 0.5}.get(s["n"], 10)
            rate = (1 + s["block"]) * (gain if point == "adjusted" else 1)
            rows.append(
                dict(
                    s,
                    point=point,
                    gib_s=rate,
                    slow=rate / 2,
                    p99_ms=1 / rate,
                )
            )
        result = list(comparisons(rows))
        self.assertEqual(len(result), 27)
        primary = next(
            r
            for r in result
            if isinstance(r["kib"], list) and r["control"] == "calibrated"
        )
        self.assertEqual(primary["gib_s"]["paired_ratios"], [1] * 5)
        with self.assertRaisesRegex(ValueError, "incomplete length block"):
            list(comparisons(rows[1:]))


if __name__ == "__main__":
    unittest.main()
