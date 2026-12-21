import unittest
import time

from adaptive_load_summary import (
    RELAY_READS_48,
    expected_config,
    full_batches,
    verify_config,
)
from long_prefix import cumulative_frame
from prefix_summary import (
    LAYER_BYTES,
    LAYERS,
    PAGE_BYTES,
    audit_batch,
    verify_page_check,
)
from replay import Stream


class PrefixAuditTest(unittest.TestCase):
    def test_sweep_rejects_swapped_bandwidth_or_changed_margin(self):
        configs = {}
        for rank in range(2):
            config = expected_config("adaptive16", rank, "host")
            del config["rpc_server_hostname"]
            configs[str(rank)] = config
        verify_config("adaptive16", configs)
        with self.assertRaisesRegex(ValueError, "configuration"):
            verify_config("adaptive", configs)
        configs["1"]["policy"][0]["gpu_read_relay"]["adaptive"]["margin_us"] = 540
        with self.assertRaisesRegex(ValueError, "configuration"):
            verify_config("adaptive16", configs)

    def test_sweep_requires_real_relay_admissions(self):
        reference = {str(index): str(index) for index in range(48)}
        check = dict(
            page_sha256=reference,
            checked_bytes=48 * PAGE_BYTES,
            destination_gpu=2,
            relay_admissions={},
        )
        verify_page_check("direct4", 0, check, reference, RELAY_READS_48)
        with self.assertRaisesRegex(ValueError, "relay hop"):
            verify_page_check("adaptive16", 0, check, reference, RELAY_READS_48)
        check["relay_admissions"]["0->2"] = dict(requests=702, bytes=702 * LAYER_BYTES)
        verify_page_check("adaptive16", 0, check, reference, RELAY_READS_48)
        with self.assertRaisesRegex(ValueError, "relay count"):
            verify_page_check("adaptive", 0, check, reference, RELAY_READS_48)

    def test_full_pair_requires_all_layers_on_both_ranks(self):
        pair = [
            dict(batch_id=1, target=24, send_ns=10, end_ns=100, ttft_ms=duration)
            for duration in (88, 89)
        ]
        layers = [
            [10 + index, 11 + index, 48 * LAYER_BYTES, 0] for index in range(LAYERS)
        ]
        result = full_batches(pair, [layers, layers])
        self.assertEqual(result[1][:2], (24, [88, 89]))
        self.assertFalse(full_batches(pair, [layers, layers[:-1]]))
        partial = [*layers[:-1], [50, 51, 24 * LAYER_BYTES, 0]]
        self.assertFalse(full_batches(pair, [layers, partial]))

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
