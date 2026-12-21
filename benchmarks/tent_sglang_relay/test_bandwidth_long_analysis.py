import unittest

from bandwidth_lengths import SHAPES, requests
from bandwidth_long_analysis import LAYERS, NS, PAGE_BYTES, timeline, windows


class AnalysisTest(unittest.TestCase):
    def test_completion_boundaries(self):
        start = 30 * NS
        shape = SHAPES[0]
        rows = list(requests(shape))
        for row in rows:
            t = start + row["offset_ns"]
            row.update(
                send_ns=t,
                end_ns=t + 10**7,
                forward_entry_s=t / NS,
                ttft_ms=8,
                queue_ms=1,
                remote_bytes=2 * PAGE_BYTES * row["pages"],
                group=(row["index"],),
            )
        rows[239]["end_ns"] = start + 60 * NS
        rows[-1]["end_ns"] = start + 361 * NS
        rows[-1]["group"] = None
        rows[-1]["remote_bytes"] = 0
        data = list(windows(rows, shape, start))
        self.assertEqual([v["completed"] for v in data], [239, 241, 480, 480, 240, 239])
        self.assertEqual(data[1]["pending_begin"], 1)
        self.assertEqual(data[1]["pending_end"], 0)
        self.assertEqual(data[-1]["pending_end"], 1)
        self.assertEqual(data[-1]["full"], 239)
        self.assertLess(data[-1]["remote_bytes"], data[-1]["expected_bytes"])
        rows[240]["end_ns"] = start + 59 * NS
        with self.assertRaises(ValueError):
            list(windows(rows, shape, start))

    def test_member_and_layer_identity(self):
        row = dict(
            index=0,
            input_sha="digest",
            pages=90,
            read_pages=90,
            offset_ns=0,
            group=(0,),
            spacing="L",
            entry=10,
            starts=(11, 12),
            returns=(list(range(13, 13 + LAYERS)), list(range(14, 14 + LAYERS))),
            queue_ms=0,
            ttft_ms=2,
            e2e_ms=4,
            token=2000010,
        )
        other = dict(row, returns=([2_000_000] * LAYERS, [1_000_000] * LAYERS))
        out = list(timeline(2, "dl02", "cl02", [row], [other]))
        self.assertEqual(len(out), LAYERS)
        self.assertEqual(out[-1]["layer"], LAYERS)
        self.assertEqual(out[0]["test_return_skew_ms"], 1)
        self.assertAlmostEqual(out[-1]["base_entry_to_return_ms"], 30 / 1e6)
        other["group"] = None
        self.assertFalse(list(timeline(2, "dl02", "cl02", [row], [other])))
        other["input_sha"] = "changed"
        with self.assertRaises(ValueError):
            list(timeline(2, "dl02", "cl02", [row], [other]))
