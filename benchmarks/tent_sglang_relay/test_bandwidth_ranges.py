import itertools
import unittest
from collections import Counter

from bandwidth_ranges import (
    COUNTS,
    LAYERS,
    LAYER_BYTES,
    NIC,
    PAGE_BYTES,
    PROBES,
    RANK_CPUS,
    ROUNDS,
    SIZES,
    VISIBLE,
    WARM_ROUNDS,
    check_samples,
    contrasts,
    decision,
    order,
    paired_sessions,
    summarize,
    validate_probe,
    workload,
)
from run_bandwidth_ranges import affinity, read_session, session
from unittest.mock import patch
from types import SimpleNamespace


class RangeTest(unittest.TestCase):
    def test_checks_all_reader_threads(self):
        with patch(
            "run_bandwidth_ranges.Path.iterdir",
            return_value=[SimpleNamespace(name="14"), SimpleNamespace(name="16")],
        ), patch("os.sched_getaffinity", return_value={50, 52}, create=True), patch(
            "os.sched_setaffinity", create=True
        ) as setter:
            self.assertEqual(affinity({50, 51, 52}, pin=True), 2)
            self.assertEqual(setter.call_count, 2)
            with self.assertRaises(ValueError):
                affinity({50, 51})

    def test_exhaustive_orders_and_prefix_boundaries(self):
        blocks = order()
        self.assertEqual(len({k for b in blocks for k in b.values()}), 18)
        self.assertEqual(
            set(map(tuple, blocks)), set(itertools.permutations(blocks[0]))
        )
        starts = list(itertools.accumulate((0, *SIZES)))
        distinct = set()
        for b in range(1, 7):
            warm, steps = workload(b)
            self.assertEqual((warm, steps), workload(b))
            distinct.add(tuple(steps))
            self.assertEqual(len(warm), WARM_ROUNDS * len(COUNTS))
            self.assertEqual(
                Counter(n for _, n in steps), dict.fromkeys(COUNTS, ROUNDS)
            )
            for i, n in warm + steps:
                self.assertIn(i, starts)
                self.assertIn(i + n, starts)
                self.assertEqual(
                    starts.index(i + n) - starts.index(i), 1 if n <= 60 else 2
                )
        self.assertEqual(len(distinct), 6)
        for begin in PROBES:
            self.assertIn(begin, starts)
            self.assertIn(begin + max(COUNTS), starts)

    def test_anonymous_two_rank_span(self):
        a = [0, 48, 100, 800, [20] * 27]
        b = [0, 48, 200, 900, [24] * 27]
        pair = list(paired_sessions([a], [b], [(0, 48)]))
        stats = summarize(pair)
        self.assertEqual(stats["duration_ms"]["mean"], 800 / 1e6)
        self.assertEqual(stats["calls_ms"]["mean"], 648 / 1e6)
        self.assertEqual(stats["skew_us"]["mean"], 0.1)
        self.assertEqual(stats["nbytes"], 96 * PAGE_BYTES)
        for bad in ([], [[1, 48, *b[2:]]], [[*b[:4], [1] * 26]], [[*b[:4], [26] * 27]]):
            with self.assertRaises(ValueError):
                list(paired_sessions([a], bad, [(0, 48)]))
        with self.assertRaises(ValueError):
            list(paired_sessions([a, a], [b, b], [(0, 48)] * 2))

    def test_worker_requires_a_full_return_and_closes_failed_session(self):
        class Store:
            end = calls = 0
            wrong = False

            def batch_get_session_start(self, keys):
                return [0] * len(keys)

            def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
                self.calls += 1
                return [v[0] - self.wrong for v in sizes]

            def batch_get_session_end(self, keys):
                self.end += 1
                return 0

        prepared = session(list(range(120)), 32, 5, 48)
        self.assertEqual(prepared[2], list(range(5, 53)))
        self.assertEqual(len(prepared[3]), LAYERS)
        for j, (_, ptrs, sizes, offsets) in enumerate(prepared[3]):
            self.assertEqual(sizes, [[LAYER_BYTES]] * 48)
            self.assertEqual(offsets, [[j * LAYER_BYTES]] * 48)
            self.assertEqual(
                ptrs, [[32 + i * PAGE_BYTES + j * LAYER_BYTES] for i in range(48)]
            )
        store = Store()
        read_session(store, prepared)
        self.assertEqual(store.calls, LAYERS)
        store.wrong = True
        with self.assertRaises(RuntimeError):
            read_session(store, prepared)
        self.assertEqual(store.end, 2)

    def test_ready_route_and_reference(self):
        probe = dict(
            binding="a",
            rank=0,
            visible=VISIBLE,
            cpus=list(RANK_CPUS[0]),
            thread_counts=[12, 12],
            route=[21] * 27,
            ready_copies=567,
            references=[["f" * 64] * 108, ["0" * 64] * 108],
        )
        validate_probe(probe, "ready", 0, "a")
        for change in (
            dict(binding="b"),
            dict(rank=1),
            dict(ready_copies=0),
            dict(route=[21] * 26),
            dict(references=[["0" * 64] * 108] * 2),
        ):
            with self.assertRaises(ValueError):
                validate_probe(dict(probe, **change), "ready", 0, "a")
        with self.assertRaises(ValueError):
            validate_probe(probe, "relay", 0, "a")

    def test_monitor_rejects_wrong_traffic_or_extra_processes(self):
        def point(n):
            return dict(
                ns=n * 100,
                end_ns=n * 100 + 1,
                groups_ok=True,
                gpus=4,
                donor={
                    "num_running_reqs": 0,
                    "num_queue_reqs": 0,
                    "num_requests_total": 120,
                },
                nic={k: {"PortRcvData": n * 253} for k in NIC},
                donor_tx=[220 * n, 220 * n],
            )

        a, b = point(0), point(1)
        self.assertEqual(
            check_samples([a, b], 2, 99, 1000, True)["relay_fraction"], 0.44
        )
        for wrong in [
            dict(ns=97),
            dict(groups_ok=False),
            dict(donor_tx=[0, 0]),
            dict(gpus=3),
            dict(donor=dict(a["donor"], num_requests_total=121)),
            dict(nic=a["nic"]),
        ]:
            with self.assertRaises(ValueError):
                check_samples([a, dict(b, **wrong)], 2, 99, 1000, True)
        with self.assertRaises(ValueError):
            check_samples([a, b], 2, 99, 1000, False)

    def test_gate_uses_single_request_blocks(self):
        blocks = order()
        times = {"direct": 40, "relay": 35, "ready": 34}
        reports = {
            n: dict(
                single_ms=times[a],
                **{str(k): dict(duration_ms=dict(mean=times[a])) for k in COUNTS},
            )
            for b in blocks
            for a, n in b.items()
        }
        result = contrasts(blocks, reports)["ready_vs_relay"]["single"]
        self.assertEqual(result["deltas_ms"], [-1] * len(blocks))
        self.assertTrue(decision(blocks, reports, result))
        for change in [dict(mean_ms=0), dict(ci95_ms=[-2, 0.36])]:
            self.assertFalse(decision(blocks, reports, dict(result, **change)))


if __name__ == "__main__":
    unittest.main()
