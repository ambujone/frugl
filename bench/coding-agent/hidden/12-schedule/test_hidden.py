import unittest
from datetime import date as D

from billing.schedule import due_dates


class Hidden(unittest.TestCase):
    def test_short_months(self):
        want = [D(2026, 1, 31), D(2026, 2, 28), D(2026, 3, 31), D(2026, 4, 30), D(2026, 5, 31)]
        self.assertEqual(due_dates(D(2026, 1, 31), 5), want)

    def test_quarter(self):
        want = [D(2026, 11, 30), D(2027, 2, 28), D(2027, 5, 30)]
        self.assertEqual(due_dates(D(2026, 11, 30), count=3, every="quarter"), want)

    def test_leap_year(self):
        got = due_dates(D(2024, 2, 29), 5, every="year")
        self.assertEqual(got[1:], [D(2025, 2, 28), D(2026, 2, 28), D(2027, 2, 28), D(2028, 2, 29)])

    def test_until(self):
        want = [D(2026, 1, 31), D(2026, 2, 28)]
        self.assertEqual(due_dates(D(2026, 1, 31), until=D(2026, 2, 28)), want)
        self.assertEqual(due_dates(D(2026, 1, 31), until=D(2026, 3, 30)), want)
        self.assertEqual(due_dates(D(2026, 1, 31), until=D(2026, 1, 30)), [])

    def test_both(self):
        self.assertEqual(len(due_dates(D(2026, 1, 1), count=2, until=D(2026, 12, 31))), 2)
        self.assertEqual(len(due_dates(D(2026, 1, 1), count=20, until=D(2026, 12, 31))), 12)
        self.assertEqual(due_dates(D(2026, 1, 1), count=0), [])

    def test_errors(self):
        with self.assertRaises(ValueError):
            due_dates(D(2026, 1, 1))
        with self.assertRaises(ValueError):
            due_dates(D(2026, 1, 1), 2, every="week")
