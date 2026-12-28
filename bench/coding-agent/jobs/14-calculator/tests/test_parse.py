import unittest

from calc.parse import evaluate


class Parse(unittest.TestCase):
    def test_order(self):
        self.assertEqual(evaluate("2 + 3 * 4"), 14)
        self.assertEqual(evaluate("(2 + 3) * 4 / 2 - 1"), 9)
