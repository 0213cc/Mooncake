import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bandwidth_holder import DEVICES, measure
from bandwidth_open import load, write
from bandwidth_snapshot import SPACING, rebind


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.snapshot = self.root / "snapshot"
        self.fresh = self.root / "updated"
        for start, folder in ((1, self.snapshot), (3, self.fresh)):
            folder.mkdir()
            write(folder / "warm_window.json", dict(warm_mode="prefix", start_ns=start))
            write(folder / "prompts.json", ["alpha"])
            write(folder / "setup.json", dict(remote_pages=5940))
            (folder / "warm.jsonl.gz").write_bytes(str(start).encode())
        self.source = dict(study=SPACING, previous_end_ns=2)
        write(self.root / "source.json", self.source)

    def change(self, label="alpha"):
        prior = [dict(input_sha="alpha", output_sha="x")]
        replacement = [dict(input_sha=label, output_sha="y")]
        order = [dict(direct="dp01")]
        with (
            patch("bandwidth_snapshot.verify", return_value=(self.source, order)),
            patch("bandwidth_snapshot.inputs", return_value=(self.source, [], prior)),
            patch("bandwidth_snapshot.records", return_value=[]),
            patch("bandwidth_snapshot.audit_warm", return_value=replacement),
        ):
            return rebind(self.root, self.fresh)

    def test_warm_output_is_reported(self):
        meta = self.change()
        self.assertEqual(load(self.root / "source.json")["recovery"], meta)
        self.assertNotEqual(meta["prior_warm_sha256"], meta["actual_warm_sha256"])
        self.assertEqual(meta["output_differences"], 1)
        self.assertEqual((self.snapshot / "warm.jsonl.gz").read_bytes(), b"3")

    def test_rejects_drift(self):
        with self.assertRaises(ValueError):
            self.change("different")
        write(self.fresh / "setup.json", dict(remote_pages=5939))
        with self.assertRaises(ValueError):
            self.change()
        self.assertEqual((self.snapshot / "warm.jsonl.gz").read_bytes(), b"1")

    def test_never_replace_after_start(self):
        (self.root / "dp01").mkdir()
        with self.assertRaises(ValueError):
            self.change()
        self.assertNotIn("recovery", load(self.root / "source.json"))

    def test_holder_accounting(self):
        (self.root / "status").write_text("VmRSS:\t50 kB\n")
        for key, value in (
            ("current", "120"),
            ("max", "150"),
            ("events", "oom 1\noom_kill 1"),
        ):
            (self.root / ("memory." + key)).write_text(value + "\n")
        devices = [dict(ifname=name, qp=i, mr=7) for i, name in enumerate(DEVICES)]
        row = measure(self.root, self.root, list(reversed(devices)))
        self.assertEqual(row["rss_bytes"], 51200)
        self.assertEqual(row["oom_kill"], 1)
        self.assertEqual(row["mlx5_7_qp"], 3)
        self.assertEqual(row["mlx5_4_mr"], 7)
        with self.assertRaises(KeyError):
            measure(self.root, self.root, devices[:-1])
