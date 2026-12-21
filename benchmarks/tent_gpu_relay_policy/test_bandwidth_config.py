import json
import tempfile
import unittest
from pathlib import Path

from bandwidth_config import (
    DEFAULT_PROFILE,
    RAILS,
    configuration,
    read_profile,
    storage_configuration,
)


class BandwidthConfigTest(unittest.TestCase):
    def test_allocation_profile_uses_only_bytes_and_shares(self):
        profile = dict(
            version=2,
            split_alignment=65536,
            isolated=dict(share=0.625, offset_bytes=2 << 20),
            pipelined=dict(share=0.25, offset_bytes=0),
        )
        opts = dict(profile=profile, relay_enabled=True)
        cfg = configuration("reader", 0, **opts)
        self.assertEqual(
            cfg["policy"][0]["gpu_read_relay"]["adaptive"], dict(bandwidth=profile)
        )
        for line in (
            dict(share=-0.1, offset_bytes=0),
            dict(share=True, offset_bytes=0),
            dict(share=1, offset_bytes=-1),
            dict(share=1, offset_bytes=1.5),
            dict(share=1),
        ):
            with self.assertRaises(ValueError):
                read_profile(dict(profile, isolated=line))
        for change in (dict(version=2.0), dict(extra=3), dict(split_alignment=6)):
            with self.assertRaises(ValueError):
                read_profile(dict(profile, **change))
        for change in (dict(fixed_fraction=0.1), dict(no_ingress=True)):
            with self.assertRaises(ValueError):
                configuration("reader", 0, **opts, **change)

    def test_storage_uses_the_same_ports_and_bounds_the_connection_cache(self):
        holder = storage_configuration("holder")
        self.assertEqual(holder["rpc_server_hostname"], "holder")
        self.assertEqual(holder["topology"]["rdma_whitelist"], RAILS)
        transports = holder["transports"]
        self.assertEqual({k for k, v in transports.items() if v["enable"]}, {"rdma"})
        self.assertEqual(transports["rdma"]["endpoint"]["endpoint_store_cap"], 24)

    def test_explicit_switch_is_only_difference(self):
        for rank in (0, 1):
            off = configuration("reader", rank)
            on = configuration("reader", rank, relay_enabled=True)
            self.assertEqual(on["topology"]["rdma_whitelist"], RAILS)
            rule = on["policy"][0]
            self.assertTrue(
                set(rule).isdisjoint({"min_size", "devices", "remote_read_percent"})
            )
            relay = rule["gpu_read_relay"]
            self.assertEqual(relay["destination"], rank)
            self.assertEqual(relay["via"], rank + 2)
            self.assertEqual(relay["ingress_nic"], f"mlx5_{4+rank}")
            self.assertTrue(relay["relay_enabled"])
            relay["relay_enabled"] = False
            self.assertEqual(off, on)

    def test_model_and_fixed_sweeps_have_no_implicit_caps(self):
        for rank in (0, 1):
            for share in (None, 0, 0.75, 1):
                config = configuration(
                    "reader", rank, relay_enabled=True, fixed_fraction=share
                )
                adaptive = config["policy"][0]["gpu_read_relay"]["adaptive"]
                self.assertEqual(set(adaptive), {"bandwidth"})
                self.assertEqual(adaptive["bandwidth"].get("fixed_fraction"), share)

    def test_execution_depth_is_independent_of_policy_and_quota(self):
        self.assertEqual(
            configuration("reader", 0)["staging"],
            dict(relay_depth=1, chunk_count=64, relay_metrics=False),
        )
        for enabled in (False, True):
            control = configuration("reader", 1, relay_enabled=enabled)
            for depth in (1, 2, 3, 4, 8, 16):
                config = configuration(
                    "reader",
                    1,
                    relay_enabled=enabled,
                    relay_depth=depth,
                    staging_chunks=128,
                    relay_metrics=True,
                )
                self.assertEqual(
                    config.pop("staging"),
                    dict(
                        relay_depth=depth,
                        chunk_count=128,
                        relay_metrics=True,
                    ),
                )
                self.assertEqual(
                    config, {k: v for k, v in control.items() if k != "staging"}
                )
        config = configuration(
            "reader",
            0,
            relay_enabled=True,
            relay_depth=8,
            fixed_fraction=1,
        )
        self.assertEqual(config["staging"]["relay_depth"], 8)
        self.assertEqual(
            set(config["policy"][0]["gpu_read_relay"]["adaptive"]), {"bandwidth"}
        )

    def test_explicit_caps_are_independent(self):
        for limits in (
            dict(max_inflight_bytes=18 << 20),
            dict(max_inflight_slots=32),
            dict(max_inflight_bytes=18 << 20, max_inflight_slots=32),
        ):
            config = configuration("reader", 0, relay_enabled=True, **limits)
            adaptive = config["policy"][0]["gpu_read_relay"]["adaptive"]
            adaptive.pop("bandwidth")
            self.assertEqual(adaptive, limits)

    def test_fixed_and_ablations(self):
        config = configuration(
            "reader",
            0,
            relay_enabled=True,
            fixed_fraction=0.5,
            no_feedback=True,
            no_ingress=True,
            no_backlog=True,
            rail_path="/tmp/rail",
        )
        self.assertEqual(config["transports"]["rdma"]["relay_rail_path"], "/tmp/rail")
        costs = config["policy"][0]["gpu_read_relay"]["adaptive"]["bandwidth"]
        self.assertEqual(costs["fixed_fraction"], 0.5)
        self.assertEqual(costs["feedback_weight"], 0)
        self.assertFalse(costs["use_backlog"])
        self.assertFalse(costs["use_ingress"])
        self.assertNotIn("fixed_fraction", read_profile(DEFAULT_PROFILE))

    def test_no_silent_bad_configuration(self):
        for options in [
            dict(relay_enabled=1),
            dict(relay_depth=0),
            dict(relay_depth=-2),
            dict(relay_depth=True),
            dict(relay_depth=1.5),
            dict(relay_depth=9),
            dict(relay_depth=8, staging_chunks=63),
            dict(staging_chunks=2**42),
            dict(staging_chunks=4.5),
            dict(staging_chunks=-1),
            dict(staging_chunks=True),
            dict(relay_metrics=1),
            dict(fixed_fraction=0.5),
            dict(relay_enabled=True, fixed_fraction=float("nan")),
            dict(relay_enabled=True, fixed_fraction=1.1),
            dict(max_inflight_slots=32),
            dict(relay_enabled=True, max_inflight_slots=-1),
            dict(relay_enabled=True, max_inflight_bytes=0),
            dict(relay_enabled=True, max_inflight_bytes=True),
            dict(relay_enabled=True, max_inflight_slots=2**64),
            dict(rail_path="relative"),
        ]:
            with self.assertRaises(ValueError):
                configuration("reader", 0, **options)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "profile.json")
            for update in [
                dict(use_ingress=1),
                dict(split_alignment=3),
                dict(extra=42),
                dict(relay_us_per_mib=0),
                dict(feedback_ttl_us=0),
                dict(feedback_weight=2),
            ]:
                path.write_text(
                    json.dumps(dict(read_profile(DEFAULT_PROFILE), **update))
                )
                with self.assertRaises(ValueError):
                    read_profile(path)


if __name__ == "__main__":
    unittest.main()
