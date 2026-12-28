import unittest

from invoice import invoice_total, line_total


class Simple(unittest.TestCase):
    def test_line(self):
        t = line_total({"price": 10, "count": 2, "rate": 19})
        self.assertEqual((float(t["net"]), float(t["tax"]), float(t["gross"])), (20.0, 3.8, 23.8))

    def test_empty(self):
        self.assertEqual(float(invoice_total([])["gross"]), 0.0)
