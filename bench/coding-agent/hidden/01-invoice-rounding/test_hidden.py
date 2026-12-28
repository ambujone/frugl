import unittest
from decimal import Decimal as D

from invoice import invoice_total, line_total


class Hidden(unittest.TestCase):
    def test_half_a_cent_goes_up(self):
        self.assertEqual(line_total({"price": 1.005, "count": 1, "rate": 0})["net"], D("1.01"))
        self.assertEqual(line_total({"price": "2.675", "count": 1, "rate": 0})["gross"], D("2.68"))

    def test_type_and_places(self):
        for t in (line_total({"price": 3, "count": 1, "rate": 7}), invoice_total([])):
            for v in t.values():
                self.assertIsInstance(v, D)
                self.assertEqual(v.as_tuple().exponent, -2)

    def test_total_is_the_sum_of_rounded_lines(self):
        lines = [{"price": "0.13", "count": 1, "rate": 19}] * 3
        self.assertEqual(
            invoice_total(lines), {"net": D("0.39"), "tax": D("0.06"), "gross": D("0.45")}
        )

    def test_float_rate(self):
        t = line_total({"price": "100", "count": 1, "rate": 8.1})
        self.assertEqual(t["tax"], D("8.10"))
        self.assertEqual(t["gross"], D("108.10"))
