import unittest
from fractions import Fraction

from linalg.solve import solve


class Solve(unittest.TestCase):
    def test_two(self):
        self.assertEqual(solve([[2, 1], [1, 3]], [3, 5]), [Fraction(4, 5), Fraction(7, 5)])
