import unittest
from datetime import datetime

from desk.deadline import deadline


class Deadline(unittest.TestCase):
    def test_same_day(self):
        self.assertEqual(deadline(datetime(2026, 6, 1, 10), 2), datetime(2026, 6, 1, 12))
