import unittest

from bandwidth_guard import common_prefix, compare, event
from bandwidth_open import DECODE


class GuardReportTest(unittest.TestCase):
    def test_telemetry(self):
        self.assertFalse(event({}, 40)["overload"])
        clock = dict(requests=120, guard=dict(limit=80, first_overload_s=16.4, peak=60))
        self.assertTrue(event(clock, 80)["overload"])
        with self.assertRaises(ValueError):
            event(clock, 40)
        with self.assertRaises(ValueError):
            event({}, 80)
        clock["guard"].update(peak=40)
        with self.assertRaises(ValueError):
            event(clock, 80)

    def test_only_complete_prefix(self):
        rows = [
            dict(
                index=i,
                prompt=i,
                pages=42,
                input_sha=str(i),
                offset_ns=i * 10**9,
                prompt_tokens=21536,
                first_chunk_tokens=1,
                finish=dict(type="length"),
                output_tokens=DECODE,
                retractions=0,
                queue_s=0.1,
                ttft_ms=101,
                e2e_ms=110,
                send_ns=0,
                body_sent_ns=2,
                end_ns=110000000,
            )
            for i in range(4)
        ]
        self.assertEqual(common_prefix(rows[:2], rows)[0]["queue_ms"], 100)
        with self.assertRaises(ValueError):
            common_prefix([rows[0], rows[2]], rows)
        with self.assertRaises(ValueError):
            common_prefix([dict(rows[0], offset_ns=100)], rows)

    def test_pairing(self):
        blocks = [dict(direct="d1", relay="c1"), dict(relay="c2", direct="d2")]
        vals = {
            name: dict(ttft_ms=k, queue_ms=k - 1, outside_ms=1)
            for name, k in (("d1", 100), ("d2", 200), ("c1", 80), ("c2", 220))
        }
        changes = compare(blocks, vals)["relay_minus_direct"]
        self.assertEqual(changes["deltas_ms"], [-20, 20])
        self.assertEqual(changes["mean_ms"], 0)


if __name__ == "__main__":
    unittest.main()
