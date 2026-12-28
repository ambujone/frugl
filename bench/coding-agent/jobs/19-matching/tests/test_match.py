import unittest

from finance.match import match


class Match(unittest.TestCase):
    def test_match(self):
        inv = [{"id": 1, "customer": "a", "amount": 5, "date": "2026-05-01"}]
        pay = [{"id": 9, "customer": "a", "amount": 5, "date": "2026-05-02"}] * 2
        self.assertEqual(match(inv, pay), [(9, 1), (9, None)])
