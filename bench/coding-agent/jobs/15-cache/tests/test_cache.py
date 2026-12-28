import unittest

from store.cache import Cache


class Basic(unittest.TestCase):
    def test_set(self):
        c = Cache(2, 10)
        c.set("a", 1)
        self.assertEqual((c.get("a"), c.get("b"), c.get("b", 5)), (1, None, 5))
