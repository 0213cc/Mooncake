import unittest
from bandwidth_prefix_effects import (
    by_context,
    common_reads,
    group,
    isolated_deltas,
    mirrors,
    summarize,
)
from bandwidth_lengths import requests, SHAPES


class PrefixTests(unittest.TestCase):
    def test_pair_identity_and_repeats(self):
        row = dict(
            index=0,
            prompt=3,
            spacing="L",
            pages=108,
            input_sha="abc",
            offset_ns=100,
            ttft_ms=20,
            output_sha="a",
        )
        other = dict(row, ttft_ms=17, output_sha="b")
        self.assertEqual(group([row], [other]), {("L", 3): [(-3, True)]})
        for key in ("index", "prompt", "spacing", "pages", "input_sha", "offset_ns"):
            with self.assertRaisesRegex(ValueError, "Unpaired inputs"):
                group([row], [dict(other, **{key: None})])

    def test_prefix_summary_distinguishes_pair_and_block_wins(self):
        blocks = [[(-2, False), (-1, False), (4, True)]] * 4 + [[(-1, False)] * 3] * 2
        info = summarize(blocks, 3)
        self.assertEqual(info["requests_per_arm"], 18)
        self.assertEqual(info["faster_blocks"], 2)
        self.assertEqual(info["faster_pairs"], 14)
        self.assertEqual(info["different_outputs"], 4)
        self.assertEqual(info["median_pair_delta_ms"], -1)
        self.assertAlmostEqual(info["delta_ms"], -1 / 9)
        for bad in [blocks[:-1], blocks[:-1] + [[]]]:
            with self.assertRaisesRegex(ValueError, "Incomplete prefix"):
                summarize(bad, 3)

    def test_same_arm_repeats_keep_positions_and_content(self):
        for shape in SHAPES:
            rows = list(requests(shape))
            for r in rows:
                r.update(
                    input_sha=str(r["prompt"]), output_sha="a", ttft_ms=r["window"]
                )
            seq = [r for r in rows if r["spacing"] == "L"]
            seq[-1]["output_sha"] = "b"
            x = mirrors(rows, "L")
            self.assertEqual(x["different"], 1)
            self.assertEqual(x["pairs"], 240)
            self.assertEqual(x["ttft_delta_ms"], x["second"] - x["first"])
            self.assertEqual(mirrors(rows, "U")["pairs"], 480)
            seq[-1]["offset_ns"] -= 10
            with self.assertRaisesRegex(ValueError, "repeated input"):
                mirrors(rows, "L")

    def test_same_input_across_rates_does_not_imply_a_correct_reference(self):
        row = dict(
            prompt=5,
            pages=54,
            input_sha="abc",
            output_sha="a",
            spacing="H",
            running=0,
            next_before_end=False,
            group=(3,),
        )
        observations = [
            ("direct", row),
            ("direct", dict(row, running=1, output_sha="b")),
            ("relay", dict(row, spacing="U", next_before_end=True, output_sha="b")),
            ("relay", dict(row, spacing="U", group=(3, 4), output_sha="c")),
        ]
        a, b = by_context(observations)
        self.assertEqual(a["isolated"], 1)
        self.assertEqual(b["isolated"], 0)
        self.assertEqual(b["outputs_all"], 3)
        self.assertEqual(b["outputs_isolated"], 1)
        self.assertEqual(b["different_from_isolated"], 2)
        self.assertEqual(b["absent_in_direct"], 1)
        for new in (dict(row, output_sha="c"), dict(row, running=2)):
            # Multiple isolated outputs or no isolated outputs.
            subset = observations[1:] + [("fixed", new)]
            if not new["running"]:
                subset.append(observations[0])
            self.assertTrue(
                all(r["different_from_isolated"] is None for r in by_context(subset))
            )
        for patch in (
            dict(input_sha="x"),
            dict(pages=108),
            dict(prompt=0),
            dict(group=()),
        ):
            with self.assertRaises(ValueError):
                list(by_context(observations + [("fixed", dict(row, **patch))]))

    def test_common_subset_uses_three_arms_but_not_the_output(self):
        runs = {}
        for arm, delta in (("direct", 0), ("relay", -3), ("fixed", -1)):
            runs[arm] = [
                dict(
                    index=i,
                    input_sha=str(i),
                    spacing=s,
                    offset_ns=i,
                    output_sha=arm,
                    group=(i,),
                    running=(arm == "fixed" and i == 0),
                    next_before_end=(arm == "relay" and i == 1),
                    ttft_ms=20 + delta,
                    queue_ms=1,
                    before_ms=2,
                    store_ms=10 + delta,
                    gap_ms=3,
                    after_ms=4,
                    e2e_ms=34 + delta,
                    tpot_ms=2,
                )
                for i, s in enumerate("LHULHUL")
            ]
        runs["direct"][-1]["group"] = (5, 6)
        self.assertEqual(
            [p["fixed"]["index"] for p in common_reads(runs)], [2, 3, 4, 5]
        )
        result = list(isolated_deltas([runs]))
        self.assertEqual(len(result), 9)
        for d in result:
            self.assertEqual(d["different"], d["matched"])
            self.assertEqual(d["matched"], 2 if d["spacing"] == "U" else 1)
            self.assertEqual(d["ttft_delta_ms"], d["store_delta_ms"])
        self.assertEqual(result[0]["ttft_delta_ms"], -3)
        runs["relay"][2]["after_ms"] += 1
        with self.assertRaisesRegex(ValueError, "Non-additive"):
            list(isolated_deltas([runs]))
        runs["fixed"][0]["offset_ns"] += 1
        with self.assertRaisesRegex(ValueError, "Different planned"):
            list(common_reads(runs))
