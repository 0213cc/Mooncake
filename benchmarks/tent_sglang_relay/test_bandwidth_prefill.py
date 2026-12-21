import unittest

from bandwidth_prefill import PAGE, SIZES, annotate, compare, extract, stats


def batch(new, tokens, cached):
    return (
        f"[t TP0] Prefill batch, #new-seq: {new}, #new-token: {tokens}, "
        f"#cached-token: {cached}, token usage: 0.4, #running-req: 0, "
        "#queue-req: 0, #pending-token: 0"
    ).encode()


def row(i, pages=42):
    t = (i + 1) * 100_000_000
    return dict(
        index=i,
        input_sha=str(i),
        output_sha=str(i),
        pages=pages,
        group=(i,),
        send_ns=t - 100_000_000,
        entry_ns=t,
        forward_entry_s=t / 1e9,
        begin_ns=t + 5_000_000,
        rank0_begin_ns=t + 5_000_000,
        finish_ns=t + 85_000_000,
        first_ns=t + 90_000_000,
        end_ns=t + 125_000_000,
        queue_ms=100,
        window=0,
        ttft_ms=190,
        after_ms=5,
        before_ms=5,
        store_ms=76,
        gap_ms=4,
    )


class PrefillTest(unittest.TestCase):
    def test_extract_only_measured_batches(self):
        log = [
            b"{'disable_overlap_schedule': False}",
            b"max_total_num_tokens=65536,",
            batch(1, 7, 0),
            batch(1, 1, 0),
            *[batch(1, 32, PAGE * 42)] * 5760,
            *[batch(1, 32, PAGE * n) for n in SIZES[:12]],
        ]
        data = extract(log)
        self.assertEqual(data, [[1, 32, 42 * PAGE, 0, 0, 0]] * 5760)
        for bad in (
            log[1:],
            log[:-1],
            log[:3] + log[4:],
            log[:10] + [b"TP0] Prefill batch, ?"] + log[11:],
        ):
            with self.assertRaises(ValueError):
                extract(bad)

    def test_separate_batches_and_timing_margin(self):
        rows = [row(i) for i in range(3)]
        rows[0].update(first_ns=287_000_000, end_ns=315_000_000)
        rows[1].update(first_ns=385_500_000, end_ns=415_000_000)
        annotate(rows, [[1, 32, 42 * PAGE, i % 2, 0, 0] for i in range(3)])
        values = stats(rows)
        self.assertEqual(values["entry_interval_ms"], 100)
        self.assertEqual(values["queued_steps"], 2)
        self.assertEqual(values["next_started"], 2)
        self.assertEqual(values["next_ended"], 1)
        self.assertEqual(values["isolated"], 1)
        test = [dict(r) for r in rows]
        test[1].update(running=0, output_sha="changed")
        result = compare(rows, test)
        self.assertEqual(result["different_changed_context"], 1)
        self.assertEqual(result["isolated"], 1)
        self.assertEqual(result["same_context"], 1)

    def test_forward_entry_belongs_to_tp0(self):
        data = [[1, 32, PAGE * 42, 0, 0, 0]]
        r = row(0)
        r["begin_ns"] = r["entry_ns"] - 1_736_320
        annotate([r], data)
        self.assertLess(r["begin_ns"], r["entry_ns"])
        r["rank0_begin_ns"] = r["begin_ns"]
        with self.assertRaises(ValueError):
            annotate([r], data)

    def test_joint_prefill_is_one_session(self):
        rows = [dict(row(0), group=(0, 1), index=i) for i in range(2)]
        rows.append(row(2))
        data = [[2, 64, 84 * PAGE, 0, 0, 0], [1, 32, 42 * PAGE, 0, 0, 0]]
        annotate(rows, data)
        values = stats(rows)
        self.assertEqual(values["joint"], 2)
        self.assertEqual(values["queued_steps"], 0)
        self.assertEqual(values["next_started"], 0)
        for bad in (data[:1], data[::-1]):
            with self.assertRaises(ValueError):
                annotate(rows, bad)
        rows[1]["group"] = None
        with self.assertRaises(ValueError):
            annotate(rows, data)


if __name__ == "__main__":
    unittest.main()
