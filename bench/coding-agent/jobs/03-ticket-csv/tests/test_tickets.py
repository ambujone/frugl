import unittest

from tickets.load import load
from tickets.stats import by_status

TEXT = "id,subject,status\n1,Login fails,open\n2,Refund,closed\n3,No mail,open\n"


class Tickets(unittest.TestCase):
    def test_load(self):
        self.assertEqual(load(TEXT)[1], {"id": "2", "subject": "Refund", "status": "closed"})

    def test_stats(self):
        self.assertEqual(by_status(TEXT), {"open": 2, "closed": 1})
