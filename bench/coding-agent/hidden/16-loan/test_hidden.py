import unittest

from loans.plan import schedule, total_interest


class Hidden(unittest.TestCase):
    def test_first_month(self):
        plan = schedule(1000000, "6", 12)
        want = {"month": 1, "payment": 86066, "interest": 5000, "principal": 81066, "balance": 918934}
        self.assertEqual(plan[0], want)
        self.assertEqual(plan[1]["interest"], 4595)

    def test_adds_up(self):
        for loan, rate, months in ((1000000, "6", 12), (25000000, "3.85", 240), (99999, 7, 7), (100, "0.1", 3)):
            plan = schedule(loan, rate, months)
            self.assertEqual([p["month"] for p in plan], list(range(1, months + 1)))
            self.assertEqual(plan[-1]["balance"], 0)
            self.assertEqual(sum(p["principal"] for p in plan), loan)
            self.assertEqual(len({p["payment"] for p in plan[:-1]}), 1)
            balance = loan
            for p in plan:
                self.assertEqual(p["payment"], p["interest"] + p["principal"])
                balance -= p["principal"]
                self.assertEqual(p["balance"], balance)
                self.assertTrue(all(type(v) is int for v in p.values()))
            self.assertEqual(total_interest(plan), sum(p["payment"] for p in plan) - loan)

    def test_no_interest(self):
        self.assertEqual([p["payment"] for p in schedule(1000, 0, 3)], [333, 333, 334])
        self.assertEqual(total_interest(schedule(1000, "0", 3)), 0)

    def test_one_month(self):
        self.assertEqual(schedule(120000, 12, 1), [{"month": 1, "payment": 121200, "interest": 1200, "principal": 120000, "balance": 0}])

    def test_exact_half(self):
        # 50 * 0.12 / 12 is half a cent.
        self.assertEqual(schedule(50, "12", 2)[0]["interest"], 1)

    def test_errors(self):
        for bad in ((0, 1, 1), (1, -1, 1), (1, 1, 0)):
            with self.assertRaises(ValueError):
                schedule(*bad)
