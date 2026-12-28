import unittest

from store.cache import Cache


class Hidden(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.c = Cache(2, 10, clock=lambda: self.now)

    def test_last_used_stays(self):
        self.c.set("a", 1)
        self.c.set("b", 2)
        self.c.get("a")
        self.c.set("c", 3)
        self.assertEqual([self.c.get(k) for k in "abc"], [1, None, 3])

    def test_write_again(self):
        self.c.set("a", 1)
        self.c.set("b", 2)
        self.c.set("a", 3)
        self.assertEqual((len(self.c), self.c.get("b")), (2, 2))
        self.c.set("a", 4)
        self.c.set("d", 5)
        self.assertEqual([self.c.get(k) for k in "abd"], [4, None, 5])

    def test_time(self):
        self.c.set("a", 1)
        self.now += 9.5
        self.assertEqual(self.c.get("a"), 1)
        self.now += 0.5
        self.assertEqual(self.c.get("a", "gone"), "gone")
        self.assertEqual(len(self.c), 0)

    def test_write_renews(self):
        self.c.set("a", 1)
        self.now += 6
        self.c.set("a", 2)
        self.now += 6
        self.assertEqual(self.c.get("a"), 2)

    def test_gone_ones_leave_first(self):
        self.c.set("a", 1)
        self.now += 6
        self.c.set("b", 2)
        self.c.get("a")
        self.now += 5
        self.c.set("c", 3)
        self.assertEqual((self.c.get("b"), self.c.get("c"), len(self.c)), (2, 3, 2))

    def test_get_or(self):
        calls = []

        def make():
            calls.append(1)

        self.assertIsNone(self.c.get_or("a", make))
        self.assertIsNone(self.c.get_or("a", make))
        self.assertEqual(len(calls), 1)
        with self.assertRaises(ZeroDivisionError):
            self.c.get_or("b", lambda: 1 / 0)
        self.assertEqual(len(self.c), 1)
        self.now += 10
        self.assertEqual(self.c.get_or("a", lambda: 7), 7)
