import unittest

from bandwidth_frames import EXPECTED, selections, summary


def row(i, frames=EXPECTED):
    return dict(
        index=i,
        offset_ns=i // 2,
        input_sha=str(i),
        spacing="B",
        frame_counts=frames,
    )


class FrameTest(unittest.TestCase):
    def test_strict_and_paired_cuts(self):
        left = list(map(row, range(6)))
        right = list(left)
        right[0] = row(0, [[1, 2], *EXPECTED[1:]])
        right[2] = row(2, [[1, 1], [3, 4], *EXPECTED[3:]])
        self.assertEqual(
            summary(right),
            dict(
                inputs=6,
                first_longer=1,
                ever_longer=2,
                longer_frames=2,
                skipped_steps=1,
                strict=4,
            ),
        )
        groups = dict(selections(left, right))
        self.assertEqual([len(g) for g in groups.values()], [6, 5, 4, 4])
        self.assertEqual([x["index"] for x, _ in groups["both_first"]], [2, 3, 4, 5])
        self.assertEqual([x["index"] for x, _ in groups["strict"]], [1, 3, 4, 5])

    def test_reject_wrong_id_or_pair(self):
        good = [row(0), row(1)]
        for wrong in (good[:1], [row(0), row(2)], [row(1), row(2)]):
            with self.assertRaises(ValueError):
                list(selections(good, wrong))
            with self.assertRaises(ValueError):
                list(selections(wrong, wrong))
        changed = [row(0), dict(row(1), input_sha="x")]
        with self.assertRaises(ValueError):
            list(selections(good, changed))
