import unittest

from compare_bandwidth import (
    attribution,
    check_paths,
    comparisons,
    describe,
    effects,
    path_rates,
)


def sample():
    for seed in (997, 998, 999, 1000, 1001):
        for w in (1, 4):
            for pt, mult in (
                ("direct", 1),
                ("shared", 1),
                ("calibrated", 4 if w == 1 else 1),
                ("model", 0.5),
                ("6", 1.25),
            ):
                yield dict(
                    seed=seed,
                    n=16,
                    length=589824,
                    w=w,
                    p=1,
                    point=pt,
                    arm="fixed" if pt == "6" else pt,
                    gib_s=30 * mult,
                    p99_ms=1 / mult,
                    cpu_s_per_gib=1,
                    fraction=1 / 3,
                    r0_gib_s=10 * mult,
                    r1_gib_s=20 * mult,
                    donor_tx=10 * mult,
                    **{f"recv_rx_mlx5_{i}": 7.5 * mult for i in range(4, 8)},
                )


class BandwidthComparisonTest(unittest.TestCase):
    def test_path_rates_and_pinned_verification(self):
        row = dict(next(sample()), path="N+R", flow_0_gib_s=20, flow_1_gib_s=10)
        for port, v in enumerate((5.1, 5.1, 10.2, 10.2), 4):
            row[f"recv_rx_mlx5_{port}"] = v
        split = path_rates(row)
        self.assertAlmostEqual(split["N"], 20)
        self.assertAlmostEqual(split["F"], 0)
        self.assertAlmostEqual(split["R"], 10)
        checked = check_paths([row, dict(row, path="D4")])
        self.assertEqual(checked["windows"], 1)
        self.assertAlmostEqual(checked["max_abs_pct_of_goodput"], 0)
        off = dict(row, fraction=0.35)
        self.assertAlmostEqual(path_rates(off)["F"], -0.5)
        self.assertAlmostEqual(check_paths([off])["max_abs_gib_s"], 0.5)
        with self.assertRaisesRegex(ValueError, "accounting"):
            check_paths([dict(row, flow_0_gib_s=19)])

    def test_attribution_is_additive_with_variable_paired_baselines(self):
        data = list(sample())
        for row in data:
            if row["point"] in ("direct", "shared"):
                row["fraction"] = 0.0
            if row["seed"] == 997 and row["point"] == "direct":
                row["gib_s"] *= 2
        rows = list(attribution(data))
        r = next(x for x in rows if x["w"] == 1 and x["point"] == "calibrated")
        self.assertAlmostEqual(r["vs_direct_pct"], 260)  # (2 + 4 * 4) / 5 - 1
        self.assertAlmostEqual(r["vs_shared_pct"], 300)
        for base in ("direct", "shared"):
            self.assertAlmostEqual(
                r[f"vs_{base}_pct"], sum(r[f"{k}_vs_{base}_pp"] for k in "NFR")
            )
        with self.assertRaisesRegex(ValueError, "unpaired|missing"):
            list(attribution(data[1:]))

    def test_block_level_ratios_and_fixed_rounding(self):
        paired = list(
            comparisons(list(sample()), {(1, 16, w): 6 for w in (1, 4)}, 6.5 / 16)
        )
        self.assertEqual(
            {r["point"] for r in paired if r["baseline"] == "constant"}, {"6"}
        )
        result = list(effects([p for p in paired if p["baseline"] == "direct"]))
        byname = {r["scope"]: r for r in result}
        overall = byname["all"]
        self.assertEqual((overall["shapes"], overall["blocks"]), (2, 5))
        self.assertEqual(overall["goodput_change_pct"], 100)
        self.assertEqual(overall["slower_rank_lo_pct"], 100)
        self.assertEqual(overall["p99_hi_pct"], -50)
        self.assertEqual(byname["sustained"]["goodput_change_pct"], 0)
        self.assertEqual(byname["drained"]["goodput_change_pct"], 300)

    def test_pairing_guard_and_rank_denominator(self):
        data = list(sample())
        info = next(describe(data, {}))
        self.assertEqual(info["balance"], 0.5)
        self.assertEqual(info["jain"], 0.9)
        self.assertAlmostEqual(
            info["rx_four_nominal_pct"], info["gib_s"] * 8 * 2**30 / 16e9
        )
        paired = list(comparisons(data))
        with self.assertRaises(ValueError):
            list(effects(paired[1:]))
        with self.assertRaises(ValueError):
            list(comparisons(data + data[:1]))


if __name__ == "__main__":
    unittest.main()
