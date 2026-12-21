import unittest

from bandwidth_activity import activity


class ActivityTest(unittest.TestCase):
    def test_nested_then_disjoint(self):
        a = [(10, 30, 100, 0), (40, 45, 80, 0)]
        b = [(10, 15, 20, 0), (25, 33, 30, 0), (45, 50, 50, 0)]
        s = activity((a, b), (1, 71))
        self.assertEqual((s["rank0_bytes"], s["rank1_bytes"]), (180, 100))
        self.assertEqual(s["either_ns"], 33)
        self.assertEqual(s["both_ns"], 10)
        self.assertAlmostEqual(
            s["active_gib_s"] * s["active_fraction"], s["wall_gib_s"]
        )

    def test_reject_wrong_timing(self):
        a = [(10, 30, 2, 0)]
        for b in ([], [(10, 200, 5, 0)], a + a, [(10, 20, 5, 1)]):
            with self.assertRaises(ValueError):
                activity((a, b), (1, 70))


if __name__ == "__main__":
    unittest.main()
