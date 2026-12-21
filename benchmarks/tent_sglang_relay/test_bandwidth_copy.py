import copy
import itertools
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from bandwidth_arrivals import (
    COUNT,
    DECODE,
    PAGE,
    SHAPES,
    SIZES,
    SUFFIX,
    audit,
    describe,
    jobs,
    offsets,
    subsets,
)
from bandwidth_copy import PULSE, SPACING, PROFILES, effects, order, validate_copy
from bandwidth_copy_config import amend
from prefix_archive import write


class ArrivalTests(unittest.TestCase):
    def test_equal_volume_independent_sends(self):
        original = [
            (i, DECODE, f"input{i}", dict(prompt=i % 120, index=i, offset_ns=i))
            for i in range(1920)
        ]
        for shape in set(SHAPES):
            schedule = list(jobs(original, shape))
            self.assertEqual(len(schedule), 4 * COUNT)
            self.assertEqual([row[2] for row in schedule], [row[2] for row in original])
            for w, label in enumerate(shape):
                current = schedule[w * COUNT : (w + 1) * COUNT]
                self.assertEqual(
                    [r[3]["prompt"] for r in current], list(range(120)) * 4
                )
                sends = Counter(r[0] for r in current)
                self.assertEqual(set(sends.values()), {1 if label == "U" else 2})
                self.assertEqual(min(sends), 60 * w)
                self.assertEqual(
                    max(sends), 60 * (w + 1) - (0.125 if label == "U" else 0.25)
                )
                self.assertEqual({r[3]["spacing"] for r in current}, {label})
            for label in "PU":
                self.assertEqual(sum(r[3]["spacing"] == label for r in schedule), 960)

    def test_describe_includes_nonmerged_and_unmatched_rows(self):
        cases = [dict(input_sha=str(i), pages=n) for i, n in enumerate(SIZES)]
        shape = SHAPES[2]
        rows = []
        for x in offsets(shape):
            pages = SIZES[x["prompt"]]
            i = x["index"]
            t = x["offset_ns"]
            row = dict(
                **x,
                input_sha=str(x["prompt"]),
                pages=pages,
                prompt_tokens=pages * PAGE + SUFFIX,
                finish=dict(type="length"),
                output_tokens=DECODE,
                first_chunk_tokens=1,
                retractions=0,
                output_sha="a" * 64,
                ttft_ms=10 + i % 2,
                e2e_ms=30,
                queue_s=0.002,
                send_ns=t,
                body_sent_ns=t + 1000,
                end_ns=t + 30_000_000,
                body_lag_ms=0.001,
                tpot_ms=2,
                lag_ms=0,
                cache={},
                store_ms=3,
                group=(i,),
            )
            rows.append(row)
        rows[0]["group"] = None
        rows[480]["group"] = rows[481]["group"] = (480, 481)
        ledger = audit(rows[::-1], cases, shape)
        groups = dict(subsets(ledger))
        self.assertEqual(len(groups["all"]), 1920)
        self.assertEqual(describe(groups["U"])["full"], 959)
        self.assertEqual(describe(groups["P"])["intended_pair"], 2)
        self.assertEqual(describe(groups["U"])["send_separation_ms"]["p95"], 125)
        self.assertEqual(describe(groups["P"])["send_separation_ms"]["p95"], 0)
        self.assertEqual(describe(groups["all"])["outside_queue_ms"], 8.5)
        rows[72]["offset_ns"] += 12
        with self.assertRaises(ValueError):
            audit(rows, cases, shape)


class CopyTests(unittest.TestCase):
    def test_gated_rotation(self):
        with self.assertRaises(ValueError):
            order(PULSE, False)
        rotation = order(PULSE, True)
        self.assertEqual(
            set(map(tuple, rotation)), set(itertools.permutations(rotation[0]))
        )
        for ready in [True, False]:
            blocks = order(SPACING, ready)
            mode = "ready" if ready else "relay"
            self.assertEqual(
                Counter(next(iter(b)) for b in blocks), {"direct": 3, mode: 3}
            )
            self.assertTrue(all(set(b) == {"direct", mode} for b in blocks))
            self.assertEqual(Counter(SHAPES), {"UPPU": 3, "PUUP": 3})
            self.assertEqual(len({n for b in blocks for n in b.values()}), 12)

    def test_interaction_within_each_restart_block(self):
        blocks = order(SPACING, True)
        data = {}
        for i, b in enumerate(blocks):
            for arm, n in b.items():
                delta = i - 5 if arm == "ready" else 3 * i
                data[n] = dict(
                    summary={
                        "U": dict(ttft_ms=dict(mean=100 + delta)),
                        "P": dict(
                            ttft_ms=dict(
                                mean=100 + delta + (i if arm == "ready" else 0)
                            )
                        ),
                    }
                )
        changes = effects(blocks, data, "direct", "ready", True)
        self.assertEqual(changes["interaction"]["deltas_ms"], list(range(6)))
        self.assertEqual(changes["interaction"]["mean_ms"], 2.5)

    def test_configuration_keeps_legacy_build_unchanged(self):
        config = dict(
            policy=[dict(gpu_read_relay=dict(relay_enabled=True))],
            transports=dict(nvlink=dict(enable=True)),
        )
        self.assertEqual(config, amend(copy.deepcopy(config), "relay", True))
        with self.assertRaises(ValueError):
            amend(copy.deepcopy(config), "direct", False)
        with self.assertRaises(ValueError):
            amend(copy.deepcopy(config), "ready", True)
        modified = copy.deepcopy(config)
        amended = amend(modified, "ready", False)
        self.assertTrue(amended["transports"]["nvlink"].pop("relay_rdma_ready"))
        self.assertEqual(config, amended)

    def test_counts_and_copy_marker_are_required(self):
        source = dict(binding_sha256="b", ready=True)
        probe = dict(
            arm="relay",
            binding_sha256="b",
            profile_sha256=PROFILES["relay"],
            depth=1,
            probe_reads=[[21] * 27] * 2,
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for rank in (0, 1):
                write(
                    folder / f"config-{rank}.json",
                    dict(
                        transports=dict(nvlink=dict(enable=True, relay_rdma_ready=True))
                    ),
                )
            write(folder / "probe.json", probe)
            write(folder / "copies.json", [567, 567])
            validate_copy(folder, source, "ready")
            with self.assertRaises(ValueError):
                validate_copy(folder, source, "relay")
            write(folder / "copies.json", [567, 566])
            with self.assertRaises(ValueError):
                validate_copy(folder, source, "ready")


if __name__ == "__main__":
    unittest.main()
