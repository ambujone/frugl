import inspect
import pathlib
import re
import subprocess
import sys
import unittest

import shop
from shop.cart import Cart
from shop.price import net_price
from shop.quote import quote


class Hidden(unittest.TestCase):
    def test_signature(self):
        self.assertIs(shop.net_price, net_price)
        self.assertEqual(net_price(199, 3, discount=10), 537)
        self.assertEqual(net_price(199, 3), 597)
        kind = inspect.signature(net_price).parameters["discount"].kind
        self.assertEqual(kind, inspect.Parameter.KEYWORD_ONLY)

    def test_discount(self):
        for bad in (-1, 101):
            with self.assertRaises(ValueError):
                net_price(100, 1, discount=bad)
        self.assertEqual(net_price(100, 1, discount=100), 0)

    def test_callers(self):
        c = Cart(discount=10)
        c.add("pen", 199, 3)
        c.add("ink", 1250)
        self.assertEqual(c.total(), 537 + 1125)
        self.assertEqual(quote("pen", 55), "pen: 55 / 4675")

    def test_script(self):
        out = subprocess.run([sys.executable, "scripts/monthly.py"], capture_output=True, text=True)
        self.assertEqual(out.stdout, "paper 14364\ntoner 26700\npens 8250\ntotal 49314\n")

    def test_no_old_name(self):
        for part in ("shop", "scripts"):
            for f in pathlib.Path(part).rglob("*.py"):
                self.assertIsNone(re.search(r"\bcalc\b", f.read_text()), f)
