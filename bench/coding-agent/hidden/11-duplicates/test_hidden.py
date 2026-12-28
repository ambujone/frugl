import copy
import unittest
from datetime import datetime, timedelta

from desk.duplicates import merge_duplicates
from desk.ticket import Ticket

START = datetime(2026, 5, 4, 9)


def at(id, hours, subject="Refund", customer="ann", priority="normal", tags=()):
    return Ticket(id, customer, subject, START + timedelta(hours=hours), priority, list(tags))


class Hidden(unittest.TestCase):
    def test_merge(self):
        tickets = [
            at(3, 5, "RE: fwd:  refund ", priority="low", tags=["mail", "money"]),
            at(1, 0, "Refund", tags=["web"]),
            at(2, 3, " refund", priority="high", tags=["web", "mail"]),
        ]
        before = copy.deepcopy(tickets)
        got = merge_duplicates(tickets)
        self.assertEqual(got, [at(1, 0, "Refund", priority="high", tags=["web", "mail", "money"])])
        got[0].tags.append("x")
        self.assertEqual(tickets, before)

    def test_single_ticket_is_new(self):
        t = at(1, 0, tags=["a"])
        got = merge_duplicates([t])
        got[0].tags.append("b")
        self.assertEqual(t.tags, ["a"])

    def test_others_stay_apart(self):
        got = merge_duplicates([at(1, 0), at(2, 1, customer="bob"), at(3, 2, "Refund now"), at(4, 3, "Reorder")])
        self.assertEqual([t.id for t in got], [1, 2, 3, 4])

    def test_pause(self):
        got = merge_duplicates([at(4, 145), at(1, 0), at(2, 48), at(3, 96)])
        self.assertEqual([t.id for t in got], [1, 4])

    def test_spaces(self):
        got = merge_duplicates([at(1, 0, "no  mail   today"), at(2, 1, "Re: No mail today")])
        self.assertEqual([t.subject for t in got], ["no  mail   today"])

    def test_order(self):
        got = merge_duplicates([at(7, 0, "b"), at(5, 0, "a"), at(6, 0, "A"), at(9, -1, "c")])
        self.assertEqual([t.id for t in got], [9, 5, 7])
        self.assertEqual(merge_duplicates([]), [])
