import unittest
from contextlib import redirect_stdout
from io import StringIO

from e2e_formal import BacklogGuard


class GuardTest(unittest.TestCase):
    def test_original(self):
        with self.assertRaises(ValueError):
            BacklogGuard(120)
        g = BacklogGuard(40)
        g.observe(1, 41)
        g.observe(10, 40)
        g.observe(11, 42)
        g.observe(20.99, 44)
        with redirect_stdout(StringIO()), self.assertRaises(ValueError):
            g.observe(21, 41)

    def test_still_reports_the_old_threshold_and_aborts_at_new_limit(self):
        g = BacklogGuard(80)
        with redirect_stdout(StringIO()):
            g.observe(0, 42)
            g.observe(10, 43)
            g.observe(15, 82)
            g.observe(24, 80)
            g.observe(30, 90)
            g.observe(39, 81)
            self.assertEqual(g.report(), dict(limit=80, first_overload_s=10, peak=90))
            with self.assertRaises(ValueError):
                g.observe(40, 81)


if __name__ == "__main__":
    unittest.main()
