import unittest
from datetime import datetime

from desk.ticket import Ticket


class Tickets(unittest.TestCase):
    def test_defaults(self):
        t = Ticket(1, "ann", "Hi", datetime(2026, 1, 1))
        self.assertEqual((t.priority, t.tags), ("normal", []))
