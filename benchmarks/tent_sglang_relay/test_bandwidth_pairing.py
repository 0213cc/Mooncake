import unittest

from bandwidth_pairing import compare, describe, pairs, separate_stats


def row(i, entry, token, group):
    return dict(
        index=i,
        window=0,
        pages=42 if i % 2 == 0 else 48,
        spacing="P",
        group=group,
        send_ns=0,
        body_sent_ns=i * 100_000,
        forward_entry_s=entry / 1000,
        ttft_ms=token,
        queue_ms=1,
        starts=((entry + 4) * 1_000_000, (entry + 3) * 1_000_000),
        returns=([(entry + 37) * 1_000_000], [(entry + 38) * 1_000_000]),
    )


class PairingTest(unittest.TestCase):
    def test_separate_and_reversed(self):
        data = [row(0, 70, 132, (0,)), row(1, 5, 127, (1,))]
        result = list(pairs(data))
        r = result[0]
        self.assertEqual(r["shape"], "separate")
        self.assertTrue(r["reversed"])
        self.assertTrue(r["overlap"])
        self.assertEqual(r["early_start_ms"], 3)
        self.assertEqual(r["early_end_ms"], 38)
        self.assertEqual(r["late_start_ms"], 68)
        self.assertEqual(r["late_end_ms"], 103)
        self.assertEqual(r["between_ms"], 30)
        self.assertEqual(r["early_token_ms"], 122)
        self.assertTrue(r["end_before_first"])
        self.assertEqual(describe(result)["ttft_ms_mean"], 129.5)
        self.assertEqual(separate_stats(result)["matched_pairs"], 1)

    def test_tie_with_one_complete_session(self):
        result = list(pairs([row(0, 5, 115, (0, 1)), row(1, 5, 116, (0, 1))]))
        r = result[0]
        self.assertEqual(r["shape"], "together")
        self.assertFalse(r["overlap"])
        self.assertTrue(r["tie"])
        self.assertEqual(compare(result, result), [[], []])

    def test_membership_and_tolerance(self):
        x = row(0, 5, 71, (0,))
        y = row(1, 70, 118, (1,))
        a = list(pairs([x, y]))
        self.assertFalse(a[0]["overlap"])
        other = list(pairs([x, dict(y, group=(1, 2))]))
        self.assertEqual(other[0]["shape"], "other")
        self.assertEqual(compare(a, other), [[], []])
        self.assertEqual(compare(a, a), [a, a])
        partial = list(pairs([x, dict(y, group=None)]))
        self.assertEqual(partial[0]["shape"], "partial")
        self.assertIsNone(separate_stats([])["between_ms"])
        with self.assertRaises(ValueError):
            list(pairs([x, dict(y, window=1)]))
        with self.assertRaises(ValueError):
            list(pairs([x]))
