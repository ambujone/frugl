import unittest
from fractions import Fraction

from loans.rounding import round_cents


class Rounding(unittest.TestCase):
    def test_half(self):
        self.assertEqual(round_cents(Fraction(5, 2)), 3)
