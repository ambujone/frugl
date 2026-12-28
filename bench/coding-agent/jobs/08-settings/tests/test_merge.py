import unittest

from settings.merge import merge


class Merge(unittest.TestCase):
    def test_flat(self):
        self.assertEqual(merge({"a": 1, "b": 2}, {"b": 3}), {"a": 1, "b": 3})
