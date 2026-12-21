import unittest

from bandwidth_sessions import describe, rank_sessions
from prefix_summary import LAYERS, LAYER_BYTES


class SessionsTest(unittest.TestCase):
    def test_membership_and_partial_reads(self):
        rows = [
            dict(
                index=i,
                prompt=i % 2,
                send_ns=10 + 30 * (i // 2),
                end_ns=35 + 30 * (i // 2),
            )
            for i in range(3)
        ]
        cases = [dict(prompt=0, keys=[0, 1]), dict(prompt=1, keys=[2])]
        sessions = [[32, [0, 1, 2]], [61, [0]]]
        layers = [[12, 13, 3 * LAYER_BYTES, 0]] * LAYERS + [
            [43, 44, LAYER_BYTES, 0]
        ] * LAYERS
        data = rank_sessions(rows, cases, sessions, layers)
        self.assertEqual(data[0], ((0, 1), LAYERS / 1e6, 12, 13))
        self.assertEqual(data[0], data[1])
        self.assertIsNone(data[2])
        for altered in (
            layers[:-1],
            layers + [layers[0]],
            [[9, 12, 3 * LAYER_BYTES, 0]] + layers[1:],
        ):
            with self.assertRaises(ValueError):
                rank_sessions(rows, cases, sessions, altered)

    def test_pairing_by_index(self):
        rows = [
            dict(
                index=i,
                offset_ns=i,
                input_sha="x",
                output_sha="y",
                pages=42,
                window=0,
                group=(i,),
                before_ms=0.2,
                gap_ms=0.3,
                after_ms=0.5,
                store_ms=1,
                ttft_ms=3,
                queue_ms=1,
            )
            for i in range(3)
        ]
        other = [
            rows[0],
            dict(rows[1], group=(1, 2), output_sha="z"),
            dict(rows[2], group=(1, 2)),
        ]
        report = describe(rows, other)
        self.assertEqual(report["different"], 1)
        self.assertEqual(report["same_complete"], 1)
        self.assertEqual(report["different_same_complete"], 0)
        self.assertEqual(report["test_merged"], 2)
        self.assertEqual(report["test_matched_after_ms"], 0.5)
        with self.assertRaises(ValueError):
            describe(rows, list(reversed(rows)))


if __name__ == "__main__":
    unittest.main()
