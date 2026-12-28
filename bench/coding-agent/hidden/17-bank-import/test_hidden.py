import unittest

from bank.amount import parse_amount
from bank.statement import balance

GOOD = {
    "1,234.56": 123456, "1.234,56": 123456, "1 234,56": 123456, "1'234.56": 123456,
    "1,234,567.89": 123456789, "1.234.567": 123456700, "1234": 123400, "1.234": 123400,
    "1,234": 123400, "12,5": 1250, "0.29": 29, "1.15": 115, "€ 12.00": 1200, "12,00 EUR": 1200,
    "$5": 500, "-12.00": -1200, "12.00-": -1200, "(12.00)": -1200, "- 12.00": -1200, "€ -12.00": -1200,
    " 7,00 CHF ": 700, "0,07": 7,
}
BAD = ["", "  ", "abc", "12.345,6.7", "1,23,456.00", "1.2345", "--5", "-5-", "(-5)", "12 PTS", "EUR", "1..2", "-"]


class Hidden(unittest.TestCase):
    def test_good(self):
        for text, want in GOOD.items():
            got = parse_amount(text)
            self.assertEqual(got, want, text)
            self.assertIs(type(got), int)

    def test_bad(self):
        for text in BAD:
            with self.assertRaises(ValueError, msg=repr(text)) as e:
                parse_amount(text)
            self.assertIn(text, str(e.exception))

    def test_statement(self):
        lines = ["2026-05-01;rent;(900,00)", "2026-05-02;pay;2.500,10 EUR", "2026-05-03;coffee;-0.29"]
        self.assertEqual(balance(lines), 159981)
