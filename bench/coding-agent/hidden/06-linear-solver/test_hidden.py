import random
import unittest
from fractions import Fraction

from linalg import solve as m


class Hidden(unittest.TestCase):
    def test_swaps_rows(self):
        self.assertEqual(m.solve([[0, 1], [1, 0]], [2, 3]), [3, 2])
        self.assertEqual(m.solve([[1, 1, 1], [1, 1, 2], [1, 2, 1]], [6, 9, 8]), [1, 2, 3])

    def test_singular(self):
        for b in ([1, 2], [1, 3]):
            with self.assertRaises(m.Singular):
                m.solve([[1, 2], [2, 4]], b)
        self.assertTrue(issubclass(m.Singular, ValueError))

    def test_shapes(self):
        for a, b in (([[1, 2]], [1]), ([[1, 0], [0, 1]], [1]), ([[1, 2], [3]], [1, 2])):
            with self.assertRaises(ValueError) as e:
                m.solve(a, b)
            self.assertNotIsInstance(e.exception, m.Singular)

    def test_keeps_the_input(self):
        a, b = [[0, 2], [3, 4]], [2, 7]
        x = m.solve(a, b)
        self.assertEqual((a, b), ([[0, 2], [3, 4]], [2, 7]))
        self.assertEqual(x, [1, 1])
        self.assertTrue(all(isinstance(v, Fraction) for v in x))

    def test_random(self):
        r = random.Random(1)
        done = 0
        while done < 50:
            a = [[r.randint(-1, 1) for _ in range(4)] for _ in range(4)]
            x = [r.randint(-5, 5) for _ in range(4)]
            b = [sum(p * q for p, q in zip(row, x)) for row in a]
            try:
                got = m.solve(a, b)
            except m.Singular:
                continue
            self.assertEqual(got, x)
            done += 1
