import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bandwidth_share import order, read, verify
from prefix_archive import write


class ShareTest(unittest.TestCase):
    def test_balanced_new_restarts(self):
        blocks = order()
        self.assertEqual(
            [next(iter(b)) for b in blocks],
            ["fixed", "relay", "relay", "fixed", "fixed", "relay"],
        )
        self.assertEqual(
            {k for b in blocks for k in b.values()},
            {f"{p}{i:02d}" for p in "fc" for i in range(1, 7)},
        )
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            write(dest / "order.json", blocks)
            with patch("bandwidth_share.frozen") as checked:
                self.assertEqual(verify(dest), blocks)
                self.assertEqual(checked.call_count, 2)
                blocks[0] = dict(reversed(blocks[0].items()))
                write(dest / "order.json", blocks)
                with self.assertRaises(ValueError):
                    verify(dest)

    def test_profile_probes_and_run_order(self):
        source = dict(binding_sha256="abcdef", depth=1, reference=["bytes"])
        data = (source, [], [])
        with tempfile.TemporaryDirectory() as tmp, patch(
            "bandwidth_share.read_run", return_value=([], {})
        ) as check:
            root = Path(tmp)
            for arm, name, n in (("fixed", "f01", 18), ("relay", "c01", 21)):
                folder = root / name
                folder.mkdir()
                write(folder / "window.json", dict(start_ns=20, end_ns=25))
                probe = dict(source, probe_reads=[[n] * 27 for _ in (0, 1)])
                write(folder / "probe.json", probe)
                self.assertEqual(read(root, arm, name, data, 19)[2], 25)
                check.assert_called_with(
                    folder, [], [], "relay", root / f"{arm}.json", ["bytes"]
                )
                with self.assertRaises(ValueError):
                    read(root, arm, name, data, 20)
                for bad in (
                    dict(depth=2),
                    dict(binding_sha256="other"),
                    dict(probe_reads=[[n] * 27]),
                    dict(probe_reads=[[n] * 27, [39 - n] * 27]),
                ):
                    write(folder / "probe.json", dict(probe, **bad))
                    with self.assertRaises(ValueError):
                        read(root, arm, name, data, 19)


if __name__ == "__main__":
    unittest.main()
