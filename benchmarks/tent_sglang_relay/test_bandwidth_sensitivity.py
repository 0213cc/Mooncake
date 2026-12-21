import json
import tempfile
import unittest
from pathlib import Path

from bandwidth_sensitivity import PAIRS, analyze, balanced_order


class SensitivityTest(unittest.TestCase):
    def check_summary(self, natural, count):
        order = balanced_order()[:count]
        request_count = 5760 if natural else 7200
        shifts = [-1, -3, -2, -2, 0, -4][:count]
        runs = {}
        pairs = {}
        for index, block in enumerate(order):
            for arm, name in block.items():
                offset = shifts[index] if arm == "relay" else 0
                value = 90 + index + offset
                metrics = dict(
                    ttft_ms=dict(
                        mean=value, p50=value - 1, p95=value + 7, p99=value + 9
                    ),
                    queue_ms=dict(mean=5 + (arm == "relay")),
                    e2e_ms=dict(mean=value + 50),
                )
                total = (request_count * (1 << 20)) * (3 if arm == "shared" else 2)
                if natural:
                    runs[name] = dict(
                        summary={
                            "all": dict(
                                metrics,
                                scheduled_ttft_ms=dict(mean=value + 4),
                                requests=request_count,
                            )
                        },
                        rank_bytes=[total // 2] * 2,
                    )
                else:
                    runs[name] = dict(
                        requests=dict(metrics=metrics, completed=request_count),
                        scheduled_ttft_ms=dict(mean=value + 4),
                        remote_bytes=total,
                    )
        for base, test in PAIRS:
            label = f"{test}_vs_{base}"
            deltas = shifts if test == "relay" else [0] * count
            if natural:
                pairs[label] = {"all": dict(deltas_ms=deltas)}
            else:
                pairs[test if base == "direct" else label] = {
                    "all": dict(changes=dict(ttft_ms_mean=dict(delta_ms=deltas)))
                }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "order.json").write_text(json.dumps(order))
            obj = {"arms": runs, ("deltas" if natural else "blocks"): pairs}
            (path / "summary.json").write_text(json.dumps(obj))
            entries = {(x["base"], x["test"], x["measure"]): x for x in analyze(path)}
            self.assertEqual(len(entries), 27)
            ttft = entries["direct", "relay", "mean_ms"]
            self.assertEqual(ttft["mean_delta"], -2)
            self.assertEqual(ttft["test_before_blocks"], count // 2)
            self.assertAlmostEqual(ttft["omit_one_min"], -2.4 if count == 6 else -2.5)
            self.assertAlmostEqual(ttft["omit_one_max"], -1.6 if count == 6 else -1.5)
            self.assertAlmostEqual(ttft["test_before_delta"], -3)
            self.assertEqual(
                entries["shared", "relay", "outside_queue_ms"]["mean_delta"], -3
            )
            self.assertEqual(
                entries["shared", "relay", "remote_mib_per_request"]["mean_delta"], -1
            )
            shifts[0] += 2
            (path / "summary.json").write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError, "Inconsistent paired"):
                list(analyze(path))

    def test_replay(self):
        self.check_summary(False, 6)

    def test_natural(self):
        self.check_summary(True, 3)


if __name__ == "__main__":
    unittest.main()
