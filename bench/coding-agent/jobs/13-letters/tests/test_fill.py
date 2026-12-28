import unittest

from letters.fill import fill


class Fill(unittest.TestCase):
    def test_fill(self):
        self.assertEqual(fill("Dear {{name}}, no. {{n}}", {"name": "Ann", "n": 7}), "Dear Ann, no. 7")
