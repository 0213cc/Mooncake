import unittest
from collections import Counter

from e2e_pilot import audit_reads, window_stats
from e2e_workload import SIZES, WINDOWS, arrivals, select_cases, verify_placement
from long_prefix import DECODE, PAGE, SUFFIX, page_keys
from prefix_summary import LAYERS, LAYER_BYTES, PAGE_BYTES


class EndToEndWorkloadTest(unittest.TestCase):
    def test_two_passes_have_identical_times_and_balanced_lengths(self):
        warm = list(arrivals())
        self.assertEqual(warm, list(arrivals()))
        self.assertEqual(len(warm), 5760)
        self.assertEqual([item["prompt"] for item in warm], list(range(120)) * 48)
        times = [item["offset_ns"] for item in warm]
        self.assertEqual(times, sorted(set(times)))
        self.assertLess(times[-1], 600_000_000_000)
        elapsed = 0
        for seconds, rate in WINDOWS:
            rows = [
                row
                for row in warm
                if elapsed <= row["offset_ns"] // 1_000_000_000 < elapsed + seconds
            ]
            self.assertEqual(len(rows), seconds * rate)
            self.assertEqual(rows[0]["offset_ns"], elapsed * 1_000_000_000)
            quarter = seconds * rate // 4
            self.assertEqual(
                Counter(SIZES[row["prompt"]] for row in rows),
                {42: quarter, 48: 2 * quarter, 60: quarter},
            )
            elapsed += seconds
        self.assertEqual(elapsed, 600)
        self.assertEqual(WINDOWS[-4:], ((6, 18), (54, 8), (5, 20), (55, 8)))
        self.assertEqual(len(list(arrivals((10,) * 10))), 6000)
        for invalid in ((2,) * 9, (0,) * 10, (3,) * 10):
            with self.assertRaises(ValueError):
                list(arrivals(invalid))

    def test_select_earliest_distinct_branches_without_the_shared_block(self):
        rows = [
            dict(
                timestamp=index,
                input_length=61 * PAGE + SUFFIX,
                hash_ids=[0, index + 1] + list(range(200, 260)),
            )
            for index in range(121)
        ]
        prompts = select_cases([rows[0], *reversed(rows)])
        self.assertEqual({row["hash_ids"][0] for row in prompts}, set(range(1, 121)))
        self.assertEqual(sum(row["pages"] for row in prompts), 5940)
        self.assertTrue(
            all(len(row["hash_ids"]) == row["pages"] + 1 for row in prompts)
        )
        with self.assertRaisesRegex(ValueError, "independent"):
            select_cases(rows[:119] + [dict(rows[119], timestamp=600_000)])

    def test_remote_page_check_does_not_count_the_partial_suffix(self):
        case = dict(pages=2, hash_ids=[1, 2, 3])
        keys = page_keys([1, 2], "model")
        placement = dict.fromkeys(keys, ["remote:1", PAGE_BYTES])
        self.assertEqual(verify_placement([case], placement, "model", "remote"), 2)
        for bad in (
            {},
            dict.fromkeys(keys, ["local:1", PAGE_BYTES]),
            dict.fromkeys(keys, ["remote:1", 1]),
        ):
            with self.assertRaises(ValueError):
                verify_placement([case], bad, "model", "remote")
        with self.assertRaisesRegex(ValueError, "Shared"):
            verify_placement([case, case], placement, "model", "remote")

    def test_short_window_counts_pending_and_drain_separately(self):
        rows = [
            dict(
                pages=42,
                prompt_tokens=42 * PAGE + SUFFIX,
                output_tokens=DECODE,
                send_ns=index * 100_000_000,
                end_ns=index * 100_000_000 + 250_000_000,
                ttft_ms=200,
                queue_s=0.05,
                body_lag_ms=1,
                cache={"device": 0},
            )
            for index in range(4)
        ]
        result = window_stats(rows, 0, 10)
        self.assertEqual(result["pending_mid"], 2)
        self.assertEqual(result["pending_end"], 2)
        self.assertEqual(result["drain_ms"], 150)
        self.assertAlmostEqual(result["completed_rps"], 4 / 0.55)
        self.assertEqual(result["queue_ms"]["p95"], 50)
        self.assertEqual(window_stats(rows, 0, 2)["completed_rps"], 2)

    def test_remote_audit_cross_checks_pages_layers_and_repetitions(self):
        expected = Counter(first=2 * PAGE_BYTES, second=PAGE_BYTES)
        sessions = [dict(ns=10, bytes=dict(first=PAGE_BYTES, second=PAGE_BYTES))]
        layers = [[2, 7, 2 * LAYER_BYTES, 0] for _ in range(LAYERS)]
        self.assertEqual(
            audit_reads(sessions, layers, expected), (2 * PAGE_BYTES, {2: LAYERS})
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit_reads(sessions * 2, layers * 2, expected)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit_reads(sessions, layers[:-1], expected)
        layers[-1][-1] = LAYER_BYTES
        with self.assertRaisesRegex(ValueError, "disagree"):
            audit_reads(sessions, layers, expected)


if __name__ == "__main__":
    unittest.main()
