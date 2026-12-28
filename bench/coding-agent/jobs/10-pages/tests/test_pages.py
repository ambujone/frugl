import unittest

from web.pages import page


class Pages(unittest.TestCase):
    def test_middle(self):
        want = {"items": [3, 4], "number": 2, "pages": 3, "previous": 1, "next": 3}
        self.assertEqual(page([1, 2, 3, 4, 5, 6], 2, 2), want)
