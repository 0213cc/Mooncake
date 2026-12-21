import unittest

from bandwidth_allocation import LAYER_BYTES, histogram, nearest, replay


class AllocationTest(unittest.TestCase):
    def setUp(self):
        self.profile = {
            "isolated": dict(share=0.5, offset_bytes=1835008),
            "pipelined": dict(share=23 / 64, offset_bytes=0),
        }

    def test_round_to_fewer_for_ties(self):
        line = dict(share=0.375, offset_bytes=0)
        self.assertEqual([nearest(k, line) for k in (60, 90, 108)], [22, 34, 40])
        self.assertEqual(
            [nearest(k, self.profile["isolated"]) for k in (4, 16, 32, 48, 90, 108)],
            [0, 5, 13, 21, 42, 51],
        )

    def test_aggregate_after_rounding(self):
        tx = (2 * 21 + 42) * LAYER_BYTES + 1024
        row = replay({48: 2, 90: 1}, self.profile, tx)
        self.assertEqual(row["isolated_tx_error_bytes"], 1024)
        self.assertEqual(row["sustained_bytes"], (2 * 17 + 32) * LAYER_BYTES)
        self.assertEqual(row["distinct_splits"], 3)
        self.assertTrue(row["monotone_across_sizes"])
        self.assertFalse(
            replay({16: 1, 48: 1}, self.profile, 0)["monotone_across_sizes"]
        )
        self.assertEqual(replay({48: 5}, None, 0)["isolated_bytes"], 0)

    def test_check_sequential_calls(self):
        t = [(1, 3, 9 * LAYER_BYTES, 0), (3, 5, 17 * LAYER_BYTES, 0)]
        self.assertEqual(histogram(t), {9: 1, 17: 1})
        for extra in [(4, 6, LAYER_BYTES, 0), (6, 8, 5, 0), (7, 9, LAYER_BYTES, 1)]:
            with self.assertRaises(ValueError):
                histogram(t + [extra])
