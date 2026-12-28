import unittest

from books.ledger import Ledger


class Post(unittest.TestCase):
    def test_post(self):
        l = Ledger()
        l.open("bank")
        l.open("rent")
        l.post("May", [("bank", -900), ("rent", 900)])
        self.assertEqual((l.balance("bank"), l.balance("rent")), (-900, 900))
