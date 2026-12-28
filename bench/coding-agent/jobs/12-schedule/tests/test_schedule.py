import unittest
from datetime import date

from billing.schedule import due_dates


class Schedule(unittest.TestCase):
    def test_months(self):
        got = due_dates(date(2026, 11, 15), 3)
        self.assertEqual(got, [date(2026, 11, 15), date(2026, 12, 15), date(2027, 1, 15)])
