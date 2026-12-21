import unittest

from bandwidth_replication import NS, headroom


class ReplicationTests(unittest.TestCase):
    def test_padding_does_not_fill_missing_in_window_measurements(self):
        mib = 2**20
        points = [(t * NS, n * mib) for t, n in [(-2, 8), (8, 3), (18, 4), (30, 10)]]
        self.assertEqual(
            headroom(points, 9 * NS, 17 * NS, 10 * mib),
            dict(samples=0, min_free_mib=None, padded_samples=3, padded_min_free_mib=2),
        )
        row = headroom(points, 8 * NS, 18 * NS, 10 * mib)
        self.assertEqual((row["samples"], row["min_free_mib"]), (2, 6))
        self.assertEqual(row["padded_min_free_mib"], 2)

    def test_unbracketed_window_fails(self):
        for samples in ([], [(5 * NS, 1)], [(0, 1)], [(10 * NS, 1)]):
            with self.assertRaisesRegex(ValueError, "Missing samples"):
                headroom(samples, NS, 8 * NS, 10)
