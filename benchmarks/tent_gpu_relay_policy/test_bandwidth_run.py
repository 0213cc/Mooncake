import copy
import json
import tempfile
import unittest
from pathlib import Path

from bandwidth_config import DEFAULT_PROFILE, read_profile
from bandwidth_plan import blocked, fixed_cases
from bandwidth_run import GIB, NS, PATHS, check_transport, config_for, expand, validate
from bandwidth_summary import paired, read_records, summarize
from bandwidth_switch import intervals, plan as switch_plan
from bandwidth_study import (
    choose_depth,
    deployment,
    depth_effects,
    holdout,
    select,
    separate_depths,
    time_sensitivity,
    validation_rows,
)


def config(spec, rank=0):
    return config_for(spec, "reader", rank, Path("/dev/shm/test/rails"))


def counters():
    return dict(
        workers=8,
        depth=1,
        chunks=128,
        metrics=False,
        queued=0,
        active=0,
        peak=0,
        groups=0,
        eligible=0,
        planned=0,
        admitted=0,
        completed=0,
        failed=0,
        limited=0,
        unavailable=0,
        feedback=0,
    )


def record():
    spec = expand(dict(n=16, k=4, seconds=1, seed=11, sample=False))
    t0 = NS
    ranks = []
    for rank, count in enumerate([1024, 1200]):
        size = count * spec["n"] * spec["length"]
        relay = size // 4
        after = counters()
        after.update(
            groups=count, eligible=size, planned=relay, admitted=relay, completed=relay
        )
        ranks.append(
            dict(
                rank=rank,
                t0=t0,
                start=t0 + 100 * rank,
                end=t0 + NS + rank * 2000000,
                bytes=size,
                batches=count,
                cpu_s=1.0,
                verified=True,
                p50_ns=100,
                p95_ns=200,
                p99_ns=300,
                bins_100ms=[count] + [0] * 11,
                before=counters(),
                after=after,
            )
        )
    elapsed = (max(r["end"] for r in ranks) - t0) / NS
    return dict(
        name="0000",
        spec=spec,
        ranks=ranks,
        seconds=elapsed,
        gib_s=sum(r["bytes"] for r in ranks) / elapsed / GIB,
        telemetry=[],
    )


class BandwidthPlanTest(unittest.TestCase):
    def test_reader_identity_and_lower_level_retries(self):
        started = "Transfer Engine host:45321 started successfully\n"
        check_transport(started, "host", 45321)
        check_transport("retiring it for the new connection", "host", None)
        with self.assertRaisesRegex(RuntimeError, "port mismatch"):
            check_transport(started, "host", 45322)
        for message in (
            "Detected error WQE",
            "Rail paused: local_nic=3",
            "fallback device selection for slice",
            "Endpoint failed",
            "transport retry counter exceeded",
        ):
            with self.subTest(message=message), self.assertRaisesRegex(
                RuntimeError, "transport error"
            ):
                check_transport(started + message, "host", 45321)

    def test_switching_checks_mixed_shapes_and_final_drain(self):
        line = dict(share=0.375, offset_bytes=0)
        profile = dict(version=2, split_alignment=65536, isolated=line, pipelined=line)
        models = {k: dict(profile=profile) for k in ("single", "two", "constant")}
        cases = switch_plan(dict(models=models), 1, 4400, 2, 1, 1)
        self.assertEqual(len(cases), 24)
        for c in cases:
            config(expand(c))
        spec = expand(next(c for c in cases if c["arm"] == "fixed"))
        size = 192 * spec["length"]
        via = size * 3 // 8
        after = counters()
        after.update(groups=6, eligible=size, planned=via, admitted=via, completed=via)
        row = dict(
            rank=0,
            t0=0,
            end=6 * NS,
            bytes=size,
            batches=6,
            before=counters(),
            after=after,
            shape_batches=[1] * 6,
            trace=[[i * (NS // 10), size, via, via, size] for i in range(1, 61)],
        )
        validate(spec, row, config(spec))
        span = list(intervals(dict(spec=spec, ranks=[row])))
        self.assertEqual(sum(r["admitted"] for r in span), via)
        self.assertEqual([r["w"] for r in span[::10]], [1, 4] * 3)
        row["trace"][-1][-1] -= 1
        with self.assertRaisesRegex(RuntimeError, "trace sample"):
            validate(spec, row, config(spec))
        with self.assertRaisesRegex(RuntimeError, "invalid switching"):
            expand(dict(cases[0], seconds=7))

    def test_deploy_one_depth_with_a_one_percent_tie_break(self):
        choices = [dict(n=48, w=1, p=p, k=13) for p in (1, 16)]
        trials = [
            dict(
                n=48,
                w=1,
                p=p,
                point=a,
                seed=i,
                gib_s=100.8 if p == 16 and a == "calibrated" else 100,
            )
            for i in range(5)
            for p in (1, 16)
            for a in ("13", "model", "direct", "shared", "calibrated")
        ]
        self.assertEqual(deployment(choices, trials)["selected"], 1)
        for trial in trials:
            if trial["gib_s"] > 100:
                trial["gib_s"] = 102
        self.assertEqual(deployment(choices, trials)["selected"], 16)
        with self.assertRaisesRegex(ValueError, "incomplete paired"):
            deployment(choices, trials[1:])

    def test_holdout_freezes_one_new_profile_without_changing_controls(self):
        cells = [
            dict(n=16, w=w, p=p, k=5, candidates=[0, 5, 16])
            for p in (1, 16)
            for w in (1, 4)
        ]
        original = read_profile(DEFAULT_PROFILE)
        trained = dict(original, startup_us=319)
        plan = holdout(cells, 5, 77242, profile=trained)
        trained["startup_us"] = 123
        calibrated = [c for c in plan if c["arm"] == "calibrated"]
        self.assertEqual(len(calibrated), len(cells) * 5)
        for case in plan:
            spec = expand(case)
            rule = config(spec)["policy"][0]["gpu_read_relay"]
            if case["arm"] == "calibrated":
                self.assertTrue(rule["relay_enabled"])
                self.assertEqual(
                    rule["adaptive"]["bandwidth"], dict(original, startup_us=319)
                )
            elif case["arm"] == "model":
                self.assertEqual(rule["adaptive"]["bandwidth"], original)
        for bad in (
            dict(arm="calibrated"),
            dict(arm="calibrated", profile="other.json"),
            dict(arm="model", profile=trained),
            dict(arm="fixed", profile=trained),
        ):
            with self.assertRaises(RuntimeError):
                expand(bad)
        with self.assertRaises(ValueError):
            expand(dict(arm="calibrated", profile=dict(original, fixed_fraction=0.5)))

    def test_measurement_prefix_excludes_boundary_and_uses_shared_wall_time(self):
        r = record()
        with self.assertRaisesRegex(ValueError, "invalid time prefix"):
            time_sensitivity([r], 1)
        r["spec"].update(seconds=2, measure_ns=2 * NS)
        for rank in r["ranks"]:
            rank["end"] += NS
            rank["bins_100ms"] = (
                [rank["batches"] // 2] + [0] * 9 + [rank["batches"] // 2] + [0] * 11
            )
        r["seconds"] = 2.002
        r["gib_s"] = sum(rank["bytes"] for rank in r["ranks"]) / r["seconds"] / GIB
        self.assertAlmostEqual(time_sensitivity([r], 1)["absolute_median_pct"], 0.1)

    def test_paired_blocks_cover_all_integer_ratios(self):
        cases = [
            row
            for n in [16, 32, 48]
            for w in [1, 4]
            for row in fixed_cases(n, w, 1, range(n + 1))
        ]
        self.assertEqual(len(cases), 210)
        plans = blocked(cases, 3, 555)
        self.assertEqual(plans, blocked(cases, 3, 555))
        for block in range(3):
            rows = [expand(r) for r in plans if r["block"] == block]
            self.assertEqual({r["seed"] for r in rows}, {555 + block})
            self.assertEqual(
                len({(r["arm"], r["n"], r["w"], r["k"]) for r in rows}), 210
            )
            self.assertEqual(sum(r["arm"] == "fixed" for r in rows), 198)

    def test_config_preserves_read_shape_and_rank_mapping(self):
        for name in PATHS:
            s = expand(dict(path=name, n=1, length=18 << 20))
            for rank in range(2):
                policies = {p["name"]: p for p in config(s, rank)["policy"]}
                for path in s["flows"]:
                    p = policies[path]
                    if path == "R":
                        relay = p["gpu_read_relay"]
                        self.assertEqual(relay["ingress_nic"], f"mlx5_{rank+4}")
                        self.assertEqual(
                            relay["adaptive"]["bandwidth"]["fixed_fraction"], 1
                        )
                    elif path in ("N", "F", "L"):
                        self.assertEqual(
                            p["devices"], [f"mlx5_{rank+(6 if path=='N' else 4)}"]
                        )
                    else:
                        self.assertNotIn("devices", p)
                        self.assertEqual(
                            p["transports"], ["nvlink" if path == "V" else "rdma"]
                        )
        spec = expand(dict(ks=[12, 36]))
        for rank in range(2):
            relay = config(spec, rank)["policy"][0]["gpu_read_relay"]
            self.assertEqual(
                relay["adaptive"]["bandwidth"]["fixed_fraction"], 0.25 + 0.5 * rank
            )

    def test_rank_specific_preflight_has_no_rank_field(self):
        data = record()
        spec = expand(dict(n=16, ks=[4, 12]))
        for rank, row in enumerate(data["ranks"]):
            cfg = config(spec, rank)
            if rank:
                for key in ("planned", "admitted", "completed"):
                    row["after"][key] *= 3
            validate(spec, row, cfg)
            with self.assertRaisesRegex(RuntimeError, "rank disagree"):
                validate(spec, row, config(spec, 1 - rank))
            preflight = {k: row[k] for k in ("batches", "bytes", "before", "after")}
            validate(spec, preflight, cfg)
            with self.assertRaisesRegex(RuntimeError, "expected"):
                validate(spec, preflight, config(spec, 1 - rank))

    def test_invalid_plan(self):
        for kwargs in [
            dict(w=0),
            dict(k=49),
            dict(arm="direct", k=1),
            dict(n=0),
            dict(ranks=[]),
            dict(path="unknown"),
            dict(path="V", n=2),
            dict(ks=[1]),
            dict(ks=[-1, 0]),
            dict(ks=[5, 50]),
            dict(arm="shared", ks=[1, 2]),
        ]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(RuntimeError):
                    expand(kwargs)

    def test_aggregate_counts_final_bytes_once_and_last_drain(self):
        data = record()
        row = summarize(data)
        self.assertAlmostEqual(row["gib_s"], (1024 + 1200) * 16 * 589824 / GIB / 1.002)
        self.assertAlmostEqual(row["gib_s"], row["r0_gib_s"] + row["r1_gib_s"])
        self.assertEqual(row["fraction"], 0.25)
        for key in (
            "groups",
            "eligible",
            "planned",
            "admitted",
            "completed",
            "limited",
            "failed",
            "active",
            "unavailable",
            "queued",
            "depth",
            "feedback",
        ):
            broken = copy.deepcopy(data)
            broken["ranks"][1]["after"][key] += 1
            with self.subTest(key=key):
                with self.assertRaises(RuntimeError):
                    summarize(broken)
        for key in ("verified", "t0", "start", "end", "bins_100ms"):
            broken = copy.deepcopy(data)
            broken["ranks"][0][key] = [] if key == "bins_100ms" else 0
            with self.assertRaises(ValueError):
                summarize(broken)

    def test_two_flows_only_check_relay_stream(self):
        data = record()
        spec = expand(dict(n=16, path="N+R"))
        row = data["ranks"][0]
        row["flows"] = [
            dict(
                path=path,
                batches=row["batches"] * ratio // 4,
                bytes=row["bytes"] * ratio // 4,
            )
            for path, ratio in [("N", 3), ("R", 1)]
        ]
        row["after"]["eligible"] = row["bytes"] // 4
        row["after"]["groups"] = row["batches"] // 4
        validate(spec, row, config(spec))
        row["flows"][0]["bytes"] -= 1
        with self.assertRaises(RuntimeError):
            validate(spec, row, config(spec))

    def test_worker_control_caps_only_the_diagnostic_library(self):
        data = record()
        data["spec"]["assigned_workers"] = 3
        with self.assertRaisesRegex(ValueError, "worker control"):
            summarize(data)
        for r in data["ranks"]:
            r["assigned_workers"] = 3
        self.assertEqual(summarize(data)["point"], "A3")
        data["ranks"][0]["after"]["peak"] = 4
        with self.assertRaisesRegex(RuntimeError, "exceeded"):
            summarize(data)
        with self.assertRaisesRegex(RuntimeError, "worker control"):
            expand(dict(assigned_workers=9))
        self.assertNotIn(
            "assigned_workers", config(expand(dict(assigned_workers=3)))["staging"]
        )

    def test_pairing_and_partial_blocks(self):
        rows = [
            dict(p=p, seed=seed, gib_s=p * seed)
            for p in (1, 4)
            for seed in (10, 20, 30)
        ]
        self.assertEqual(
            paired(rows, 4, 1), dict(blocks=3, ratio=0.25, lo=0.25, hi=0.25)
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            paired([*rows, rows[0]], 1, 4)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            paired(rows[:-1], 1, 4)

    def test_counters_and_redaction(self):
        data = record()
        data["spec"]["sample"] = True
        counter = dict(rx=0, tx=0, PortRcvErrors=0)
        base = dict(start=1, end=2, pids=[31, 31, 41, 41])
        for cat in ("recv", "send", "nv"):
            base[cat] = [counter.copy() for _ in range(4)]
        tail = copy.deepcopy(base)
        tail.update(start=3 * NS, end=3 * NS + 1)
        size = sum(r["bytes"] for r in data["ranks"])
        tail["recv"][0]["rx"] = tail["send"][0]["tx"] = size
        tail["nv"][1]["tx"] = size // 4
        data["telemetry"] = [base, tail]
        row = summarize(data)
        self.assertEqual(row["nic_ratio"], 1)
        self.assertEqual(row["relay_skew"], 0)
        self.assertEqual(row["wire_skew"], 0)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "0000"
            p.mkdir()
            (p / "result.json").write_text(json.dumps(data))
            archived = next(read_records(p.parent))
            for sample in archived["telemetry"]:
                self.assertNotIn("pids", sample)
                self.assertEqual(sample["processes"], 2)
        tail["processes"] = 1
        self.assertEqual(summarize(data)["wire_skew"], 0)
        for event, count in [(base, 1), (tail, 3)]:
            event["processes"] = count
            with self.assertRaisesRegex(ValueError, "GPU process"):
                summarize(data)
            event["processes"] = 2
        tail["send"][1]["PortRcvErrors"] = 1
        with self.assertRaisesRegex(ValueError, "link error"):
            summarize(data)
        data["telemetry"] = []
        with self.assertRaisesRegex(ValueError, "missing telemetry"):
            summarize(data)

    def test_minimize_worst_gap_against_the_same_block_baseline(self):
        def sample(depths, base):
            return [
                dict(w=w, k=k, p=p, seed=seed, gib_s=base * rel)
                for w in (1, 4)
                for k in (12, 24, 36)
                for p, rel in depths.items()
                for seed in range(5)
            ]

        mixed = sample({1: 1, 4: 0.99, 8: 1.04}, 70)
        wide = sample({1: 1, 12: 1.02, 16: 1.01}, 90)
        scores = choose_depth(mixed, wide)
        self.assertEqual(scores["selected"], 8)
        self.assertEqual(scores["max_loss"][8], 0)
        self.assertAlmostEqual(scores["max_loss"][12], 1 - 1.02 / 1.04)
        with self.assertRaisesRegex(ValueError, "missing anchor"):
            choose_depth(mixed, [])

    def test_screen_and_two_disjoint_peaks(self):
        seeds = (1, 2, 3)
        rows = []
        for n in (16, 32, 48):
            for w in (1, 4):
                for seed in seeds:
                    for point in ["direct", "shared", *map(str, range(n + 1))]:
                        rows.append(
                            dict(
                                n=n,
                                w=w,
                                seed=seed,
                                point=point,
                                p=1,
                                ranks="01",
                                length=589824,
                                metrics=False,
                                sample=True,
                                seconds_cfg=15,
                                gib_s=100
                                if point == "4"
                                else 98
                                if point == "9"
                                else 75,
                            )
                        )
        choices = select(rows)
        for cell in choices:
            self.assertEqual(cell["k"], 4)
            self.assertEqual(cell["near"], [4, 9])
            self.assertEqual(cell["candidates"], [0, 3, 4, 5, 8, 9, 10, cell["n"]])
        with self.assertRaisesRegex(ValueError, "incomplete scan"):
            select(rows[:-1])
        plan = holdout(choices, 2, 100, 8)
        check = []
        for case in plan:
            r = expand(case)
            label = str(r["k"]) if r["arm"] == "fixed" else r["arm"]
            check.append(
                dict(
                    r,
                    point=label,
                    gib_s=50 if label == "direct" else 100,
                    fraction=0.25,
                    p99_ms=1,
                    r0_gib_s=50,
                    r1_gib_s=50,
                    cpu_s_per_gib=0.3,
                )
            )
        self.assertEqual({r["p"] for r in check}, {1, 8})
        self.assertEqual({r["seed"] for r in check}, {100, 101})
        summary = list(validation_rows(choices, check))
        self.assertEqual(len(summary), 6 * 6)
        self.assertEqual(summary[0]["gain_pct"], 100)
        self.assertEqual(summary[0]["blocks"], 2)
        second = [dict(r, p=8, gib_s=120 if r["point"] == "12" else 80) for r in rows]
        frozen = separate_depths(rows + second)
        self.assertEqual(len(frozen), 12)
        with self.assertRaisesRegex(ValueError, "missing paired"):
            separate_depths(rows + [r for r in second if r["seed"] != 1])
        check = []
        for case in holdout(frozen, 2, 911):
            r = expand(case)
            check.append(
                dict(
                    r,
                    point=str(r["k"]) if r["arm"] == "fixed" else r["arm"],
                    gib_s=100 if r["p"] == 1 else 120,
                )
            )
        self.assertEqual(
            len({(r["p"], r["n"], r["w"], r["seed"], r["point"]) for r in check}),
            len(check),
        )
        effects = list(depth_effects(frozen, check))
        self.assertEqual(len(effects), 18)
        self.assertAlmostEqual(effects[0]["gain_pct"], 20)
        self.assertEqual((effects[0]["k_a"], effects[0]["k_b"]), (4, 12))


if __name__ == "__main__":
    unittest.main()
