import copy
import random
import time
import unittest

from finance.match import match


def slow(invoices, payments):
    out, paid = [], set()
    for p in payments:
        found = None
        for i in invoices:
            same = i["customer"] == p["customer"] and i["amount"] == p["amount"]
            if same and i["date"] <= p["date"] and i["id"] not in paid:
                found = i["id"]
                paid.add(found)
                break
        out.append((p["id"], found))
    return out


def made(r, n, customers, amounts, days):
    return [
        {"id": k, "customer": r.randrange(customers), "amount": r.randrange(amounts), "date": f"2026-05-{r.randrange(days) + 1:02}"}
        for k in range(n)
    ]


class Hidden(unittest.TestCase):
    def test_same_results(self):
        r = random.Random(3)
        for _ in range(200):
            inv, pay = made(r, 30, 3, 3, 9), made(r, 30, 3, 3, 9)
            before = copy.deepcopy((inv, pay))
            self.assertEqual(match(inv, pay), slow(inv, pay))
            self.assertEqual((inv, pay), before)

    def test_fast(self):
        r = random.Random(4)
        inv, pay = made(r, 30000, 3000, 50, 28), made(r, 30000, 3000, 50, 28)
        start = time.monotonic()
        got = match(inv, pay)
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(len(got), 30000)
