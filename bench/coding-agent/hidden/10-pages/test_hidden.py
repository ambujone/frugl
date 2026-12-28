import unittest

from web.pages import links, page


class Hidden(unittest.TestCase):
    def test_last(self):
        want = {"items": [5], "number": 3, "pages": 3, "previous": 2, "next": None}
        self.assertEqual(page([1, 2, 3, 4, 5], 3, 2), want)

    def test_first(self):
        got = page([1, 2, 3], 1, 2)
        self.assertEqual((got["previous"], got["next"]), (None, 2))

    def test_empty(self):
        want = {"items": [], "number": 1, "pages": 1, "previous": None, "next": None}
        self.assertEqual(page([], 1, 10), want)
        self.assertEqual(page([], 7, 10), want)

    def test_out_of_range(self):
        self.assertEqual(page([1, 2, 3], 0, 2)["number"], 1)
        self.assertEqual(page([1, 2, 3], -4, 2)["items"], [1, 2])
        self.assertEqual(page([1, 2, 3], 9, 2), page([1, 2, 3], 2, 2))

    def test_size(self):
        for size in (0, -1):
            with self.assertRaises(ValueError):
                page([1], 1, size)

    def test_links(self):
        self.assertEqual(links(6, 12), [1, None, 4, 5, 6, 7, 8, None, 12])
        self.assertEqual(links(1, 1), [1])
        self.assertEqual(links(1, 3), [1, 2, 3])
        self.assertEqual(links(4, 7), [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(links(5, 8), [1, None, 3, 4, 5, 6, 7, 8])
        self.assertEqual(links(1, 9), [1, 2, 3, None, 9])
        self.assertEqual(links(9, 9), [1, None, 7, 8, 9])
