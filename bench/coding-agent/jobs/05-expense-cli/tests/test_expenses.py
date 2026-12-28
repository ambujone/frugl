import unittest

from expenses.report import by_category, table


class Report(unittest.TestCase):
    def test_table(self):
        sums = by_category([("2026-01-01", "a", 1.0), ("2026-01-02", "b", 2.0)])
        self.assertEqual(table(sums).split(), ["b", "2.00", "a", "1.00", "total", "3.00"])
