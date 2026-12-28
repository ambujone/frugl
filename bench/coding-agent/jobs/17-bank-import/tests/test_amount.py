import unittest

from bank.amount import parse_amount
from bank.statement import balance


class Amount(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(parse_amount("1234.50"), 123450)

    def test_statement(self):
        self.assertEqual(balance(["2026-05-01;rent;-900.00", "2026-05-02;pay;2500.00"]), 160000)
