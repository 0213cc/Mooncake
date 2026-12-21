import unittest

from bandwidth_spacing import COUNT, PAGE, SERVER, SIZES, extract, prepare, subsets
from test_bandwidth_prefill import batch, row


class SpacingTest(unittest.TestCase):
    def test_log_and_args(self):
        args = dict(SERVER, trailing=True)
        lines = [
            repr(args).encode(),
            b"max_total_num_tokens=65536,",
            batch(1, 7, 0),
            batch(1, 1, 0),
            *[batch(2, 64, PAGE * 90)] * (2 * COUNT),
            *[batch(1, 32, PAGE * n) for n in SIZES[:12]],
        ]
        self.assertEqual(len(extract(lines)), 2 * COUNT)
        for bad in (
            [lines[0].replace(b"False", b"True"), *lines[1:]],
            lines[1:],
            lines[:4] + lines[5:],
            lines[:-1],
        ):
            with self.assertRaises(ValueError):
                extract(bad)

    def test_decomposition(self):
        r = row(0)
        r.update(
            token=r["first_ns"],
            starts=(r["rank0_begin_ns"], r["begin_ns"] - 1_000_000),
            returns=([r["finish_ns"]], [r["finish_ns"] - 2_000_000]),
        )
        prepare([r], [[1, 32, PAGE * 42, 0, 0, 0]])
        self.assertEqual((r["before_ms"], r["gap_ms"], r["after_ms"]), (4, 5, 5))
        with self.assertRaises(ValueError):
            prepare([dict(r, group=None)], [])

    def test_warmup_windows(self):
        rows = [
            dict(index=i, window=i // COUNT, spacing="PUUP"[i // COUNT])
            for i in range(4 * COUNT)
        ]
        sizes = {(k, v): len(part) for k, v, part in subsets(rows)}
        self.assertEqual(sizes["P", "full"], 960)
        self.assertEqual(sizes["U", "after_first_cycle"], 960)
        self.assertEqual(sizes["P", "after_first_cycle"], 840)
        self.assertEqual(sizes["P", "after_each_window_cycle"], 720)
        self.assertEqual(sizes["P", "after_first_window"], 480)
