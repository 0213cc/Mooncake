import unittest

from bandwidth_cohorts import FIELDS, matched, summarize


class CohortsTest(unittest.TestCase):
    def test_pairs_and_isolation_require_both_arms(self):
        a = [
            dict(
                index=i,
                input_sha=f"prompt{i}",
                output_sha="same",
                running=0,
                next_before_end=False,
                group=g,
                **dict.fromkeys(FIELDS, float(i)),
            )
            for i, g in enumerate([(0,), (1, 2), (1, 2), (3,), (4,), None, (6,)])
        ]
        b = [r.copy() for r in a]
        b[1].update(output_sha="other", queue_ms=10.0)
        b[3]["running"] = 1
        a[4]["next_before_end"] = True
        b[6]["group"] = None
        groups = matched(a, b)
        self.assertEqual(
            {k: len(v) for k, v in groups.items()},
            {"single": 3, "joint": 2, "isolated": 1},
        )
        result = summarize(groups["joint"])
        self.assertEqual(result["requests"], 2)
        self.assertEqual(result["different"], 1)
        self.assertEqual(result["base_queue_ms"], 1.5)
        self.assertEqual(result["test_queue_ms"], 6)
        self.assertIsNone(summarize([])["test_queue_ms"])
        with self.assertRaises(ValueError):
            matched(a, b[:-1])
        with self.assertRaises(ValueError):
            matched(a, b[::-1])


if __name__ == "__main__":
    unittest.main()
