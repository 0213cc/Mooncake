import itertools
import unittest
from collections import Counter

from bandwidth_lengths import LENGTHS, PAGE, SHAPES, anonymize, requests, select
from bandwidth_long import deltas
from bandwidth_long_reads import LAYERS, LAYER_BYTES, PAGE_BYTES, match, subsets
from bandwidth_long_setup import check_placement, order


class LengthTest(unittest.TestCase):
    def test_uniform_starts_and_volume(self):
        self.assertEqual(
            set(s[:3] for s in SHAPES), set(map("".join, itertools.permutations("LHU")))
        )
        self.assertEqual(len({k for b in order() for k in b.values()}), 18)
        for shape in SHAPES:
            self.assertEqual(shape, shape[::-1])
            rows = list(requests(shape))
            self.assertEqual([r["index"] for r in rows], list(range(1920)))
            groups = dict(subsets(rows))
            for key, n, pages, trimmed in [
                ("L", 480, 47520, 360),
                ("H", 480, 23760, 360),
                ("U", 960, 47520, 840),
            ]:
                self.assertEqual(len(groups[key]), n)
                self.assertEqual(sum(x["pages"] for x in groups[key]), pages)
                self.assertEqual(len(groups[key + "_steady"]), trimmed)
            times = [x["offset_ns"] for x in rows]
            self.assertEqual(times, sorted(set(times)))
            self.assertEqual(rows[0]["offset_ns"], 0)
            for i in range(6):
                plan = [x for x in rows if x["window"] == i]
                self.assertEqual(plan[0]["offset_ns"], i * 60 * 10**9)
                self.assertEqual(
                    [x["prompt"] for x in plan], list(range(60)) * (len(plan) // 60)
                )
        self.assertEqual(len(list(requests("warm"))), 60)
        with self.assertRaises(ValueError):
            list(requests("LLHHUU"))

    def test_stable_selection_and_page_ownership(self):
        rows = [
            dict(timestamp=k, input_length=110 * PAGE, hash_ids=[0] + [k] * 110)
            for k in range(60)
        ]
        rows.insert(0, rows[0])
        cases = list(select(rows))
        self.assertEqual(cases, list(select(rows)))
        self.assertEqual(len({ids[0] for _, _, ids in cases}), 60)
        self.assertEqual([n for n, _, _ in cases], list(LENGTHS))
        self.assertEqual(
            len(
                list(
                    anonymize(
                        [
                            dict(trace_row=j, input_sha="x", half_sha="y")
                            for _, j, _ in cases
                        ]
                    )
                )
            ),
            60,
        )
        rows[-1]["timestamp"] = 600000
        with self.assertRaises(ValueError):
            list(select(rows))
        keys = list(range(sum(LENGTHS)))
        table = {k: ["remote:1", PAGE_BYTES] for k in keys}
        check_placement(keys, table, "remote")
        table[25] = ["local:1", PAGE_BYTES]
        with self.assertRaises(ValueError):
            check_placement(keys, table, "remote")

    def test_identity_tracks_requested_length(self):
        cases = [dict(prompt=0, keys=[11, 12]), dict(prompt=1, keys=[13, 14])]
        rows = [
            dict(index=0, prompt=0, pages=1, spacing="H", send_ns=1, end_ns=5),
            dict(index=1, prompt=0, pages=2, spacing="L", send_ns=7, end_ns=15),
            dict(index=2, prompt=1, pages=2, spacing="L", send_ns=7, end_ns=15),
        ]
        layers = [[2, 3, LAYER_BYTES, 0]] * LAYERS + [
            [9, 10, 4 * LAYER_BYTES, 0]
        ] * LAYERS
        ids = [(4, [11]), (12, [11, 12, 13, 14])]
        groups, volume, labeled = match(rows, cases, ids, layers)
        self.assertEqual(groups[0][0], (0,))
        self.assertEqual(groups[1][0], (1, 2))
        self.assertEqual(
            volume, Counter({0: PAGE_BYTES, 1: 2 * PAGE_BYTES, 2: 2 * PAGE_BYTES})
        )
        self.assertEqual([len(labeled[k]) for k in ["L", "H"]], [LAYERS] * 2)
        for bad in [
            [(4, [12]), ids[1]],
            [ids[0], (12, [11, 12, 13, 13])],
            [(8, [11]), ids[1]],
        ]:
            with self.assertRaises(ValueError):
                match(rows, cases, bad, layers)

    def test_all_differences_are_within_block(self):
        rotation = order()[:1]
        runs = {}
        for arm, change in [("direct", 0), ("relay", 1)]:
            runs[rotation[0][arm]] = dict(
                summary={
                    k: dict(ttft_ms={"mean": 100 + x * change})
                    for k, x in zip("LHU", [-11, 1, -3], strict=True)
                }
            )
        r = deltas(rotation, runs, "direct", "relay")
        self.assertEqual(r["L_minus_U"]["mean_ms"], -8)
        self.assertEqual(r["L_minus_H"]["mean_ms"], -12)
