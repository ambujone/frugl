import unittest

from shop.cart import Cart
from shop.price import net_price
from shop.quote import quote


class Shop(unittest.TestCase):
    def test_price(self):
        self.assertEqual(net_price(199, 3, discount=10), 537)

    def test_cart(self):
        c = Cart(discount=50)
        c.add("pen", 100, 3)
        self.assertEqual(c.total(), 150)

    def test_quote(self):
        self.assertEqual(quote("pen", 55), "pen: 55 / 4675")
