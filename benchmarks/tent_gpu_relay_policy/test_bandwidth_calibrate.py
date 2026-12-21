import unittest

from bandwidth_calibrate import calibrate, constant_control, generalization, owners
from bandwidth_config import DEFAULT_PROFILE, read_profile
from bandwidth_run import expand


def sample():
    for p in (1, 16):
        for n in (16, 32, 48):
            for w in (1, 4):
                for seed in (1, 2, 3):
                    for point in ["direct", "shared", *map(str, range(n + 1))]:
                        where = n // (2 if w == 1 else 4)
                        yield dict(
                            p=p,
                            n=n,
                            w=w,
                            seed=seed,
                            ranks="01",
                            sample=True,
                            length=589824,
                            seconds_cfg=8,
                            metrics=False,
                            point=point,
                            gib_s=100 if point == str(where) else 80,
                        )


class CalibrationTest(unittest.TestCase):
    def test_global_control_uses_actual_read_granularity(self):
        mib = 1 << 20
        self.assertEqual(read_profile(DEFAULT_PROFILE)["split_alignment"], 65536)
        self.assertEqual(constant_control(10, mib, 0.25)["k"], 2)
        for share, expected in ((0, 0), (0.375, 108 << 16), (1, 18 * mib)):
            point = constant_control(1, 18 * mib, share)
            self.assertEqual(point["relay_bytes"], expected)
            self.assertEqual(point["k"], int(expected > 0))
        self.assertEqual(constant_control(1, 9 * mib, 1 / 32)["relay_bytes"], 4 << 16)
        with self.assertRaisesRegex(ValueError, "invalid constant"):
            constant_control(24, 589824, 1.1)
        plan = generalization(
            read_profile(DEFAULT_PROFILE),
            1,
            74030,
            5,
            10,
            [(24, 576, 2), (1, 18432, 4)],
            0.375,
        )
        controls = [expand(case) for case in plan if case["arm"] == "fixed"]
        self.assertEqual(len(controls), 10)
        self.assertEqual({c["k"] for c in controls}, {9, 1})

    def test_validated_grid_uses_a_common_model_at_two_depths(self):
        rows = list(sample())
        trained = calibrate(rows)
        self.assertEqual(trained["choice"], "two")
        self.assertEqual(trained["models"]["two"]["maximum_loss"], 0)
        self.assertGreater(trained["models"]["single"]["maximum_loss"], 0.1)
        self.assertEqual(len(trained["held_out_sizes"]), 3)
        self.assertEqual(trained["profile"]["isolated"]["share"], 0.5)
        self.assertEqual(trained["profile"]["pipelined"]["share"], 0.25)
        with self.assertRaisesRegex(ValueError, "screening blocks"):
            calibrate([r for r in rows if r["seed"] != 3])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            calibrate(rows[1:])

    def test_rounding_and_disjoint_inputs(self):
        cell = dict(n=10, length=1 << 20)
        self.assertEqual(owners(dict(share=0.25, offset_bytes=0), cell), 2)
        self.assertEqual(owners(dict(share=0.5, offset_bytes=10 << 20), cell), 0)
        line = dict(share=0.25, offset_bytes=0)
        profile = dict(version=2, isolated=line, pipelined=line, split_alignment=65536)
        plan = generalization(profile, 1, 73300, 5, 10, [(24, 576, 1), (16, 576, 2)])
        self.assertEqual(len(plan), 40)
        for case in plan:
            self.assertEqual("profile" in case, case["arm"] == "calibrated")
        with self.assertRaisesRegex(ValueError, "expected a new load"):
            generalization(profile, 1, 73300, 5, 10, [(16, 576, 4)])
