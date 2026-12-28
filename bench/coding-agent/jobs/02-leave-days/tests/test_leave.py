import unittest
from datetime import date

from hr.leave import leave_days


class Leave(unittest.TestCase):
    def test_week(self):
        self.assertEqual(leave_days(date(2026, 6, 1), date(2026, 6, 7)), 5)

    def test_holiday(self):
        self.assertEqual(leave_days(date(2026, 4, 27), date(2026, 5, 3)), 4)
