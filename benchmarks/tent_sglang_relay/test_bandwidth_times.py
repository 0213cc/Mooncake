from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bandwidth_times import aggregate, parts, read_prefill


class TimesTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(
            study="bandwidth-batch",
            subset="B",
            base="direct",
            test="relay",
            blocks=6,
            requests_per_arm=60,
            base_ttft_ms=14,
            test_ttft_ms=15,
            ttft_delta_ms=1,
            queue_delta_ms=0,
        )
        self.order = [dict(direct=f"d{i}", relay=f"c{i}") for i in range(6)]
        self.table = {}
        for block in self.order:
            for arm, name in block.items():
                r = int(arm == "relay")
                self.table[name, "B"] = dict(
                    requests=10,
                    ttft=14 + r,
                    queue=1,
                    before=2,
                    store=8 - 2 * r,
                    gap=1,
                    after=2 + 3 * r,
                )

    def test_complete_pairs_preserve_direction(self):
        result = parts(self.row, self.order, self.table)
        self.assertEqual(result["store_delta_ms"], -2)
        self.assertEqual(result["outside_store_delta_ms"], 3)
        self.assertEqual(result["ttft_low_ms"], 1)
        self.assertEqual(result["ttft_high_ms"], 1)

    def test_missing_or_unequal_windows(self):
        self.table["c3", "B"]["requests"] -= 1
        with self.assertRaisesRegex(ValueError, "unequal blocks"):
            parts(self.row, self.order, self.table)
        self.table.pop(("c3", "B"))
        result = parts(self.row, self.order, self.table)
        self.assertEqual(result["complete_blocks"], 5)
        self.assertIsNone(result["store_delta_ms"])

    def test_no_overlapping_subsets(self):
        self.table["c0", "P"] = dict(
            self.table["c0", "B"], before=4, ttft=17, requests=30
        )
        r = aggregate(self.table, "c0", "all")
        self.assertEqual(r["requests"], 40)
        self.assertEqual(r["ttft"], 16.5)
        self.table["c0", "B90"] = self.table["c0", "B"]
        self.assertIsNone(aggregate(self.table, "c0", "all"))

    def test_validate_each_row_and_skip_sensitivity(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            file = folder / "prefill.csv"
            head = "run,cut,spacing,requests,queue_ms,before_ms,store_ms,gap_ms,after_ms,ttft_ms\n"
            good = "c1,full,L,10,1,2,3,4,5,15\n"
            file.write_text(head + good + good.replace("full", "after_first_cycle"))
            self.assertEqual(read_prefill(folder)["c1", "L"]["ttft"], 15)
            for rows in [good.replace("15", "16"), good + good]:
                file.write_text(head + rows)
                with self.assertRaisesRegex(ValueError, "timeline"):
                    read_prefill(folder)
