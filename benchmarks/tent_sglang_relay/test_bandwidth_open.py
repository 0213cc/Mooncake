import unittest
from collections import Counter
from unittest.mock import patch

from bandwidth_open import (
    LAYERS,
    NS,
    PAGE_BYTES,
    PLAN_SHA256,
    SERIAL,
    SIZES,
    WINDOWS,
    arrivals,
    attribute_reads,
    audit_schedule,
    audit_warm,
    buckets,
    effect,
    make_order,
    pending_samples,
    session_ids,
    slices,
    warm_mismatches,
)
from e2e_workload import arrivals as original_arrivals


class OpenTest(unittest.TestCase):
    def test_pulses_preserve_inputs_and_recovery(self):
        original = list(original_arrivals())
        jobs = list(arrivals())
        self.assertEqual(jobs[:120], original[:120])
        self.assertEqual([r["prompt"] for r in jobs], [r["prompt"] for r in original])
        self.assertEqual(len(WINDOWS), 22)
        start = 0
        for seconds, rate in WINDOWS:
            rows = [r for r in jobs if start <= r["offset_ns"] < start + seconds * NS]
            self.assertEqual(len(rows), seconds * rate)
            q = len(rows) // 4
            self.assertEqual(
                Counter(SIZES[r["prompt"]] for r in rows), {42: q, 48: 2 * q, 60: q}
            )
            self.assertLessEqual((rate - 12) * seconds, 32)
            start += seconds * NS
        self.assertEqual(start, 600 * NS)

    def test_order_and_confidence_interval(self):
        blocks = make_order(6)
        self.assertEqual(blocks[:3], make_order(3))
        self.assertEqual(len(set(map(tuple, blocks))), 6)
        self.assertEqual(len({n for b in blocks for n in b.values()}), 18)
        self.assertEqual(SERIAL % 4, 0)
        with self.assertRaises(ValueError):
            make_order(4)
        self.assertEqual(effect([-1, -1, -1])["ci95_ms"], [-1, -1])

    def test_archive_rejects_invalid_pages(self):
        session = dict(ns=10, bytes={"A": PAGE_BYTES}, layer_ms=[1] * LAYERS)
        self.assertEqual(list(session_ids([session], {"A": 0}, 9, 10)), [[10, [0]]])
        self.assertEqual(list(session_ids([session], {"A": 0}, 8, 9)), [])
        for invalid in ({"A": 0}, {"A": 1}, {}, {"B": PAGE_BYTES}):
            with self.assertRaises(ValueError):
                list(session_ids([dict(session, bytes=invalid)], {"A": 0}, 9, 10))

    def test_prefix_lifetime_and_duplicate(self):
        cases = [dict(prompt=0, keys=[4, 5]), dict(prompt=1, keys=[7])]
        rows = [
            dict(index=0, prompt=0, send_ns=10, end_ns=20),
            dict(index=1, prompt=1, send_ns=15, end_ns=25),
            dict(index=2, prompt=0, send_ns=30, end_ns=40),
        ]
        batch = dict(ns=18, bytes={4: PAGE_BYTES, 5: PAGE_BYTES, 7: PAGE_BYTES})
        again = dict(ns=35, bytes={4: PAGE_BYTES})
        self.assertEqual(
            attribute_reads(rows, cases, [batch, again]),
            {0: 2 * PAGE_BYTES, 1: PAGE_BYTES, 2: PAGE_BYTES},
        )
        for broken in (
            [batch, batch],
            [dict(batch, ns=14)],
            [dict(again, ns=41)],
            [dict(again, ns=25)],
            [dict(again, bytes={4: 2 * PAGE_BYTES})],
        ):
            with self.assertRaises(ValueError):
                attribute_reads(rows, cases, broken)

    def test_window_by_send_and_by_completion(self):
        rows = [
            dict(
                a,
                send_ns=a["offset_ns"],
                end_ns=a["offset_ns"] + NS // 100,
                pages=48,
                remote_bytes=96 * PAGE_BYTES,
                ttft_ms=2,
                queue_ms=1,
                body_lag_ms=1,
            )
            for a in arrivals()
        ]
        rows[119]["end_ns"] = 61 * NS
        segments = slices(rows, dict(start_ns=0), [[1, 60 * NS, 123, 0]])
        self.assertEqual(len(segments), len(WINDOWS))
        self.assertEqual(segments[0]["coverage"], 1)
        self.assertEqual(segments[0]["remote_bytes"], 0)
        self.assertEqual(segments[1]["remote_bytes"], 123)
        self.assertEqual(segments[0]["pending_end"], 1)
        self.assertEqual(pending_samples(rows, 0)[600], 2)
        self.assertFalse(segments[-1]["stable"])
        self.assertEqual(segments[-1]["recovery_s"], 0)
        groups = dict(buckets(rows))
        self.assertEqual(len(groups["r8_initial"]), 480)
        self.assertEqual(len(groups["r8_recovery"]), 480)
        self.assertFalse(any(w["stable"] for w in segments if w["rate"] > 12))
        self.assertEqual(len(groups["all"]), 5760)

    def test_arrival_audit_rejects_silent_omission_or_substitution(self):
        cases = [dict(input_sha="k", pages=42)]
        row = dict(
            index=0,
            prompt=0,
            pages=42,
            input_sha="k",
            offset_ns=0,
            finish=dict(type="length"),
            output_tokens=8,
            first_chunk_tokens=1,
            prompt_tokens=42 * 512 + 32,
            retractions=0,
            body_sent_ns=2,
            send_ns=1,
            end_ns=3,
            ttft_ms=2,
            e2e_ms=5,
            queue_s=0.001,
            lag_ms=4,
            output_sha="0" * 64,
        )
        with patch(
            "bandwidth_open.arrivals", return_value=[dict(prompt=0, offset_ns=0)]
        ):
            self.assertEqual(audit_schedule([row], cases)[0]["scheduled_ttft_ms"], 6)
            for invalid in (
                [],
                [row, row],
                [dict(row, offset_ns=1)],
                [dict(row, error="broken")],
            ):
                with self.assertRaises(ValueError):
                    audit_schedule(invalid, cases)

        cases = [dict(input_sha=str(i), pages=p) for i, p in enumerate(SIZES)]
        seed = [
            dict(
                row,
                **a,
                index=i,
                input_sha=str(i),
                pages=SIZES[i],
                prompt_tokens=SIZES[i] * 512 + 32,
                output_sha=f"{i:064x}",
            )
            for i, a in enumerate(list(arrivals())[: len(SIZES)])
        ]
        clock = dict(plan=PLAN_SHA256, requests=len(seed), end_ns=3, warm_mode="prefix")
        self.assertEqual(audit_warm(seed, cases, clock), seed)
        for bad in (seed[:-1], seed + [seed[0]], seed[:-1] + [seed[0]]):
            with self.assertRaises(ValueError):
                audit_warm(bad, cases, clock)
        with self.assertRaises(ValueError):
            audit_schedule(seed, cases)
        for mode in ("full", "unknown"):
            with self.assertRaises(ValueError):
                audit_warm(seed, cases, dict(clock, warm_mode=mode))
        repeated = [dict(seed[1], index=len(SIZES) + 1)]
        self.assertEqual(warm_mismatches(repeated, seed), 0)
        repeated[0]["output_sha"] = "f" * 64
        self.assertEqual(warm_mismatches(repeated, seed), 1)
        self.assertEqual(warm_mismatches(repeated, seed + seed[:1] + repeated), 0)


if __name__ == "__main__":
    unittest.main()
