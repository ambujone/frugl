import unittest

from books import errors
from books.ledger import Ledger


class Hidden(unittest.TestCase):
    def setUp(self):
        self.l = Ledger()
        self.l.open("bank", limit=100)
        self.l.open("cash", limit=0)
        self.l.open("sales")

    def state(self):
        return [(self.l.balance(a), list(self.l.history(a))) for a in ("bank", "cash", "sales")]

    def refuse(self, error, pairs):
        before = self.state()
        with self.assertRaises(error):
            self.l.post("bad", pairs)
        self.assertEqual(self.state(), before)

    def test_errors_change_nothing(self):
        self.l.post("start", [("sales", -500), ("bank", 500)])
        self.refuse(errors.Unbalanced, [("bank", 5), ("sales", -4)])
        self.refuse(errors.Unbalanced, [])
        self.refuse(errors.UnknownAccount, [("bank", -5), ("stock", 5)])
        self.refuse(errors.Overdrawn, [("sales", 601), ("bank", -601)])
        self.refuse(errors.Overdrawn, [("cash", -1), ("sales", 1)])

    def test_order_of_checks(self):
        self.refuse(errors.Unbalanced, [("stock", 5)])
        self.refuse(errors.UnknownAccount, [("cash", -5), ("stock", 5)])

    def test_limit_after_the_whole_posting(self):
        self.l.post("in and out", [("cash", -5), ("cash", 5)])
        self.l.post("to the limit", [("bank", -60), ("sales", 100), ("bank", -40)])
        self.assertEqual(self.l.balance("bank"), -100)
        self.refuse(errors.Overdrawn, [("bank", -1), ("sales", 1)])
        self.refuse(errors.Overdrawn, [("cash", -1), ("sales", 2), ("cash", -1)])

    def test_history(self):
        self.l.post("a", [("sales", -7), ("cash", 3), ("cash", 4)])
        self.l.post("b", [("cash", -2), ("sales", 2)])
        self.assertEqual(self.l.history("cash"), [("a", 3), ("a", 4), ("b", -2)])
        self.assertEqual(self.l.history("bank"), [])

    def test_are_ledger_errors(self):
        self.assertTrue(issubclass(errors.Unbalanced, errors.LedgerError))
        self.assertTrue(issubclass(errors.Overdrawn, errors.LedgerError))
