import unittest

from bandwidth_outputs import compare


def sample():
    return [
        dict(
            input_sha=str(i),
            output_sha="x",
            forward_entry_s=i // 2,
            batch_id=i // 2,
            target=8,
            repeat=0,
            index=i,
            offset_ns=i * 100,
        )
        for i in range(6)
    ]


class OutputChecks(unittest.TestCase):
    def test_full_and_nonfull(self):
        a, b = sample(), sample()
        for i in (0, 3, 5):
            b[i]["output_sha"] = "y"
        record = compare((a, a, {0, 1}), (b, b, {0}))
        for tag in ("both_full", "one_full", "neither_full"):
            self.assertEqual(record[tag], 2)
            self.assertEqual(record["different_" + tag], 1)
        self.assertEqual(record["different"], 3)
        self.assertEqual(record["control_different"], 3)

    def test_timestamp_group_compares_positions_not_clocks(self):
        a, b = sample(), sample()
        for r in b:
            r["forward_entry_s"] += 100
        b[0]["forward_entry_s"] = None
        b[1]["output_sha"] = b[2]["output_sha"] = "y"
        record = compare((a, a, None), (b, b, None))
        self.assertEqual(record["same_timestamp_group"], 4)
        self.assertEqual(record["different_same_group"], 1)
        self.assertNotIn("both_full", record)

    def test_wrong_schedule_and_input(self):
        a = sample()
        for field in ("input_sha", "offset_ns", "index"):
            b = sample()
            b[0][field] = "invalid"
            with self.assertRaises(ValueError):
                compare((a, a, None), (b, a, None))
        with self.assertRaises(ValueError):
            compare((a, a, None), (a[:-1], a, None))
        with self.assertRaises(ValueError):
            compare((a, a, None), (a, a[::-1], None))


if __name__ == "__main__":
    unittest.main()
