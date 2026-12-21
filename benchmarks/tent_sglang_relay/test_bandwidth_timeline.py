import unittest

from bandwidth_timeline import FIELDS, matched, metrics


class TimelineTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(
            ttft_ms=10,
            queue_ms=1,
            e2e_ms=13,
            starts=(2_000_000, 3_000_000),
            returns=([5_000_000, 7_000_000], [4_000_000, 9_000_000]),
            entry=1_000_000,
            token=10_000_000,
            group=(0,),
            index=0,
            pages=48,
            input_sha="a",
            offset_ns=0,
            read_pages=48,
        )

    def test_latest_rank_can_change(self):
        for layer, elapsed in [(1, 4), (2, 8)]:
            result = dict(zip(FIELDS, metrics(self.row, layer), strict=True))
            self.assertEqual(result["entry_to_return"], elapsed)
            self.assertEqual(result["return_to_token"], 9 - elapsed)
            self.assertEqual(result["start_skew"], 1)
            self.assertEqual(result["token_to_end"], 3)

    def test_same_inputs_and_session_members(self):
        r = self.row
        self.assertEqual(len(matched([r], [r])[("pulse", 1, 48)]), 1)
        self.assertFalse(matched([r], [dict(r, group=(0, 1))]))
        with self.assertRaises(ValueError):
            matched([r], [dict(r, offset_ns=3)])


if __name__ == "__main__":
    unittest.main()
