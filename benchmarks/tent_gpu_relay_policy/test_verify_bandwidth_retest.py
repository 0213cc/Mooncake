import unittest

from verify_bandwidth_retest import grid_changes, verify_replacements


def point(name, depth, value, seed=7):
    return dict(
        name=name,
        spec=dict(n=16, length=589824, w=4, k=6, p=depth, seed=seed),
        gib_s=value,
    )


class RetestTest(unittest.TestCase):
    def test_replace_every_peer_and_leave_other_seeds_alone(self):
        original = [point("a", 1, 50), point("b", 16, 90), point("c", 1, 95, 8)]
        repairs = [point("x", 1, 81), point("y", 16, 92)]
        new = [point("a", 1, 81), point("b", 16, 92), original[2]]
        ledger = [
            dict(index=0, window="a", retry=True, old_gib_s=50, new_gib_s=81),
            dict(index=1, window="b", retry=False, old_gib_s=90, new_gib_s=92),
        ]
        self.assertEqual(verify_replacements(original, new, repairs, ledger, {"a"}), 1)
        with self.assertRaisesRegex(ValueError, "missing peer"):
            verify_replacements(original, new, repairs, ledger[:1], {"a"})
        with self.assertRaisesRegex(ValueError, "unaffected"):
            verify_replacements(
                original, new[:2] + [point("c", 1, 100, 8)], repairs, ledger, {"a"}
            )
        with self.assertRaisesRegex(ValueError, "bad replacement"):
            verify_replacements(original, new, repairs[::-1], ledger, {"a"})

    def test_matching_grid_and_disjoint_counts(self):
        old = [point("a", 1, 50), point("b", 16, 90)]
        new = [point("a", 1, 75), point("b", 16, 80)]
        delta = grid_changes(old, new, {"a"})
        self.assertEqual(delta["retry"]["median_change_pct"], 50)
        self.assertEqual(delta["other"]["faster"], 0)
        with self.assertRaisesRegex(ValueError, "order changed"):
            grid_changes(old, new[::-1], {"a"})
