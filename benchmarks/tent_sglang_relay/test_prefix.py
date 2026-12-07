import unittest
import time

from long_prefix import cumulative_frame
from prefix_summary import LAYER_BYTES, LAYERS, PAGE_BYTES, audit_batch
from replay import Stream


class PrefixAuditTest(unittest.TestCase):
    def test_batched_cumulative_ids_can_advance_before_serialization(self):
        stream = Stream({}, time.monotonic())
        cumulative_frame(
            stream, dict(meta_info={"completion_tokens": 1}, output_ids=[18, 21])
        )
        self.assertEqual(stream.output_ids, [18])
        cumulative_frame(
            stream,
            dict(
                meta_info={"completion_tokens": 2, "finish_reason": {"type": "length"}},
                output_ids=[18, 21],
            ),
        )
        self.assertEqual(stream.output_ids, [18, 21])
        with self.assertRaisesRegex(ValueError, "changed"):
            cumulative_frame(
                stream,
                dict(meta_info={"completion_tokens": 3}, output_ids=[18, 22, 11]),
            )

    def test_merged_pair_can_read_the_common_page_twice(self):
        members = [{"shared", "left"}, {"shared", "right"}]
        remote = {"shared": True, "left": False, "right": True}
        session = dict(
            ns=100,
            bytes={"shared": 2 * PAGE_BYTES, "left": PAGE_BYTES, "right": PAGE_BYTES},
        )
        layers = [
            [2 * index, 2 * index + 1, 3 * LAYER_BYTES, 0] for index in range(LAYERS)
        ]
        merged, pages, _ = audit_batch([session], layers, members, remote)
        self.assertTrue(merged)
        self.assertEqual(pages, 3)
        layers[-1][2] -= LAYER_BYTES
        with self.assertRaisesRegex(ValueError, "Per-layer"):
            audit_batch([session], layers, members, remote)

    def test_concurrent_inputs_can_have_separate_linker_sessions(self):
        members = [{"shared", "left"}, {"shared", "right"}]
        sessions = [
            dict(ns=60, bytes={"shared": PAGE_BYTES, "left": PAGE_BYTES}),
            dict(ns=160, bytes={"right": PAGE_BYTES}),
        ]
        layers = [
            [base + 2 * index, base + 2 * index + 1, LAYER_BYTES, 0]
            for base in (0, 100)
            for index in range(LAYERS)
        ]
        merged, pages, _ = audit_batch(
            sessions, layers, members, {"shared": False, "left": True, "right": True}
        )
        self.assertFalse(merged)
        self.assertEqual(pages, 2)
