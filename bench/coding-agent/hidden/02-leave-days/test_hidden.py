import unittest
from datetime import date

from hr.leave import leave_days


class Hidden(unittest.TestCase):
    def test_holiday_on_a_weekend(self):
        self.assertEqual(leave_days(date(2026, 9, 28), date(2026, 10, 4)), 5)
        self.assertEqual(leave_days(date(2026, 12, 21), date(2026, 12, 27)), 4)

    def test_wrong_order(self):
        with self.assertRaises(ValueError):
            leave_days(date(2026, 6, 2), date(2026, 6, 1))

    def test_half_days(self):
        monday, sunday = date(2026, 6, 1), date(2026, 6, 7)
        got = leave_days(monday, sunday, half_days=[date(2026, 6, 5)])
        self.assertEqual(got, 4.5)
        self.assertIsInstance(got, float)

    def test_half_days_that_do_not_count(self):
        monday, sunday = date(2026, 4, 27), date(2026, 5, 3)
        other = [date(2026, 5, 1), date(2026, 5, 2), date(2026, 5, 4)]
        got = leave_days(monday, sunday, half_days=other)
        self.assertEqual(got, 4)
        self.assertIsInstance(got, int)

    def test_two_half_days_are_a_float(self):
        got = leave_days(
            date(2026, 6, 1), date(2026, 6, 2), half_days={date(2026, 6, 1), date(2026, 6, 2)}
        )
        self.assertEqual(got, 1.0)
        self.assertIsInstance(got, float)
