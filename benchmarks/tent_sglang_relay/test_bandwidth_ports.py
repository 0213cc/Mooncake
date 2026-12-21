import unittest
from bandwidth_ports import bounds, NIC, NS


def sample(t, n):
    return dict(
        ns=t * NS,
        end_ns=t * NS + NS // 2,
        nic={name: dict(PortRcvData=n) for name in NIC},
        donor_tx=[n * 2, n * 3],
    )


class PortTests(unittest.TestCase):
    def test_samples_overlapping_a_boundary_are_excluded(self):
        data = [
            sample(t, v)
            for t, v in [
                (8, 2),
                (10, 8),
                (11, 12),
                (69, 34),
                (70, 40),
                (71, 41),
                (129, 96),
                (131, 102),
            ]
        ]
        a, b = bounds(data, 10 * NS + 1, "LH")
        self.assertEqual(a["mlx5_4_low_bytes"], 22)
        self.assertEqual(a["mlx5_4_high_bytes"], 39)
        self.assertEqual(b["donor1_low_bytes"], (96 - 41) * 3)
        self.assertEqual(b["donor0_high_bytes"], (102 - 34) * 2)
        self.assertEqual(b["inside_samples"], 2)
        self.assertEqual(a["end_gap_ms"], b["start_gap_ms"])

    def test_rollbacks_and_unbracketed_edges(self):
        data = [sample(t, t) for t in [9, 11, 69, 71]]
        for rows in (
            data[1:],
            data[:-1],
            data[:1] + data[-1:],
            data[:2] + [sample(65, 2)] + data[2:],
        ):
            with self.assertRaises(ValueError):
                list(bounds(rows, 10 * NS, "L"))
